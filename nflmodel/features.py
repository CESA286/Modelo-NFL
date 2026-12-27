"""Features previas al partido, calculadas de forma secuencial (sin fuga de información).

Para cada semana se ajustan ratings ofensivos/defensivos ajustados por rival con una
regresión ridge ponderada por antigüedad, usando SOLO partidos anteriores a esa semana.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

RATING_TARGETS = ["points", "off_epa", "off_sr", "pass_epa", "rush_epa"]


def to_long(games: pd.DataFrame, team_epa: pd.DataFrame | None) -> pd.DataFrame:
    """Una fila por equipo-partido."""
    base = ["game_id", "season", "week", "gameday", "postseason", "location", "div_game",
            "roof", "temp", "wind"]
    h = games[base + ["home_team", "away_team", "home_score", "away_score", "home_rest",
                      "away_rest", "home_qb_name", "away_qb_name", "home_qb_id", "away_qb_id"]].copy()
    home = h.rename(columns={"home_team": "team", "away_team": "opp", "home_score": "points",
                             "away_score": "opp_points", "home_rest": "rest", "away_rest": "opp_rest",
                             "home_qb_name": "qb", "away_qb_name": "opp_qb",
                             "home_qb_id": "qb_id", "away_qb_id": "opp_qb_id"})
    home["is_home"] = (h["location"] == "Home").astype(int)
    home["side"] = "home"
    away = h.rename(columns={"away_team": "team", "home_team": "opp", "away_score": "points",
                             "home_score": "opp_points", "away_rest": "rest", "home_rest": "opp_rest",
                             "away_qb_name": "qb", "home_qb_name": "opp_qb",
                             "away_qb_id": "qb_id", "home_qb_id": "opp_qb_id"})
    away["is_home"] = 0
    away["opp_is_home"] = (h["location"] == "Home").astype(int)
    home["opp_is_home"] = 0
    away["side"] = "away"
    long = pd.concat([home, away], ignore_index=True)
    if team_epa is not None:
        long = long.merge(team_epa, on=["game_id", "team"], how="left")
    else:
        for c in RATING_TARGETS[1:]:
            long[c] = np.nan
    long["t"] = long["season"] * 30 + long["week"]
    return long.sort_values(["t", "game_id", "side"]).reset_index(drop=True)


def _qb_change(long: pd.DataFrame) -> pd.Series:
    """1 si el QB titular es distinto al del partido anterior del equipo (misma temporada)."""
    s = long.sort_values(["team", "t"])
    prev = s.groupby(["team", "season"])["qb"].shift(1)
    chg = ((prev.notna()) & (s["qb"].notna()) & (s["qb"] != prev)).astype(int)
    return chg.reindex(long.index)


def sequential_ratings(long: pd.DataFrame, half_life: float = 10.0, alpha: float = 4.0,
                       window: float = 90.0, targets=None) -> pd.DataFrame:
    """Ratings ofensivos y defensivos pre-partido para cada fila de `long`.

    half_life y window están en 'unidades de semana' (t = temporada*30 + semana, así la
    pretemporada cuenta como ~8-10 semanas de decaimiento y se regresa a la media).
    """
    targets = targets or RATING_TARGETS
    teams = sorted(set(long["team"]) | set(long["opp"]))
    idx = {t: i for i, t in enumerate(teams)}
    n = len(teams)
    ti = long["team"].map(idx).to_numpy()
    oi = long["opp"].map(idx).to_numpy()
    tt = long["t"].to_numpy()
    home = long["is_home"].to_numpy()

    def design(rows):
        X = np.zeros((len(rows), 2 * n + 1))
        X[np.arange(len(rows)), ti[rows]] = 1.0
        X[np.arange(len(rows)), n + oi[rows]] = 1.0
        X[:, -1] = home[rows]
        return X

    out = {f"r_{c}": np.full(len(long), np.nan) for c in targets}
    out.update({f"r_off_{c}": np.full(len(long), np.nan) for c in targets})
    out.update({f"r_def_{c}": np.full(len(long), np.nan) for c in targets})
    played = long["points"].notna().to_numpy()

    for t in np.unique(tt):
        target_rows = np.where(tt == t)[0]
        train = np.where(played & (tt < t) & (tt >= t - window))[0]
        if len(train) < 200:
            continue
        w_all = 0.5 ** ((t - tt[train]) / half_life)
        Xtr = design(train)
        Xte = design(target_rows)
        for c in targets:
            y = long[c].to_numpy()[train]
            ok = ~np.isnan(y)
            if ok.sum() < 200:
                continue
            m = Ridge(alpha=alpha).fit(Xtr[ok], y[ok], sample_weight=w_all[ok])
            out[f"r_{c}"][target_rows] = m.predict(Xte)
            out[f"r_off_{c}"][target_rows] = m.coef_[ti[target_rows]]
            out[f"r_def_{c}"][target_rows] = m.coef_[n + oi[target_rows]]
    return pd.DataFrame(out, index=long.index)


def market_ratings(long: pd.DataFrame, games: pd.DataFrame) -> pd.DataFrame:
    """Puntos que el mercado le daría a cada equipo según las líneas de cierre de semanas ANTERIORES
    (ajustadas por rival, igual que los demás ratings). `mk_c`: vida media de 4 semanas; `mk_l`: 10.
    Nunca usa la línea del propio partido. Prueba 26-dic-2026: baja el error del margen en las 15
    temporadas 2012-2026 (claude/modelo-nfl-prueba-ventaja.md)."""
    ln = games.set_index("game_id")[["spread_line", "total_line"]]
    sl, tl = long["game_id"].map(ln["spread_line"]), long["game_id"].map(ln["total_line"])
    d = long.assign(imp=(tl + np.where(long["side"] == "home", 1, -1) * sl) / 2)
    return pd.DataFrame({k: sequential_ratings(d, half_life=h, alpha=1.0, targets=["imp"])["r_imp"]
                         for k, h in (("mk_c", 4.0), ("mk_l", 10.0))}, index=long.index)


QB_PRIOR = -0.10   # EPA/dropback de un QB sin historial (nivel de reemplazo)
QB_K = 250.0       # dropbacks "ficticios" del prior: encoge muestras pequeñas
QB_HALF = 45.0     # vida media en semanas (t), ~1.5 temporadas


def qb_ratings(long: pd.DataFrame, qbg: pd.DataFrame) -> pd.DataFrame:
    """Rating pre-partido del QB titular (EPA/dropback encogido) y su diferencia contra
    el titular del partido anterior del equipo."""
    t_of = long.drop_duplicates("game_id").set_index("game_id")["t"]
    q = qbg.assign(t=qbg["game_id"].map(t_of)).dropna(subset=["t"])
    hist = {k: (g["t"].to_numpy(), g["epa"].to_numpy(), g["db"].to_numpy()) for k, g in q.groupby("qb_id")}

    def rating(qid, t):
        if not isinstance(qid, str) or qid not in hist:
            return QB_PRIOR, 0.0
        tt, e, d = hist[qid]
        m = tt < t
        w = 0.5 ** ((t - tt[m]) / QB_HALF)
        se, sd = float(np.sum(w * e[m])), float(np.sum(w * d[m]))
        return (se + QB_PRIOR * QB_K) / (sd + QB_K), sd

    s = long.sort_values(["team", "t"])
    # titular faltante (partidos futuros sin anunciar): el último titular del equipo
    qid = s["qb_id"].copy()
    qid = qid.where(qid.notna(), s.groupby("team")["qb_id"].ffill())
    prev = qid.groupby(s["team"]).shift(1)
    tvals = s["t"].to_numpy()
    r, n, rp = [], [], []
    for a, b, t in zip(qid.to_numpy(), prev.to_numpy(), tvals):
        x, dbs = rating(a, t)
        r.append(x); n.append(dbs)
        rp.append(rating(b, t)[0] if isinstance(b, str) else x)
    out = pd.DataFrame({"qb_rating": r, "qb_db": n, "qb_delta": np.array(r) - np.array(rp),
                        "qb_id_used": qid.to_numpy()}, index=s.index)
    return out.reindex(long.index)


def build_features(games: pd.DataFrame, team_epa: pd.DataFrame | None, qbg: pd.DataFrame | None = None,
                   **rating_kw) -> pd.DataFrame:
    long = to_long(games, team_epa)
    long = pd.concat([long, sequential_ratings(long, **rating_kw)], axis=1)
    if {"spread_line", "total_line"} <= set(games.columns):
        long = pd.concat([long, market_ratings(long, games)], axis=1)
    if qbg is not None:
        long = pd.concat([long, qb_ratings(long, qbg)], axis=1)
        o = long[["game_id", "team", "qb_rating"]].rename(columns={"team": "opp", "qb_rating": "opp_qb_rating"})
        long = long.merge(o, on=["game_id", "opp"], how="left")
    long["qb_change"] = _qb_change(long)
    # el cambio de QB del rival
    opp = long[["game_id", "team", "qb_change"]].rename(columns={"team": "opp", "qb_change": "opp_qb_change"})
    long = long.merge(opp, on=["game_id", "opp"], how="left")
    dome = long["roof"].isin(["dome", "closed"])
    long["dome"] = dome.astype(int)
    long["wind_f"] = np.where(dome, 0, long["wind"].fillna(8)).clip(0, 40)
    long["cold"] = np.where(dome, 0, (long["temp"].fillna(55) < 32).astype(int))
    long["rest_diff"] = (long["rest"].fillna(7) - long["opp_rest"].fillna(7)).clip(-7, 7)
    long["short_rest"] = (long["rest"].fillna(7) <= 5).astype(int)
    long["off_bye"] = (long["rest"].fillna(7) >= 12).astype(int)
    long["div_game"] = long["div_game"].fillna(0)
    long["neutral"] = (long["location"] != "Home").astype(int)
    return long


FEATURES = [
    "r_points", "r_off_epa", "r_off_sr", "r_pass_epa", "r_rush_epa",
    "is_home", "opp_is_home", "rest_diff", "short_rest", "off_bye", "dome", "wind_f", "cold",
    "div_game", "postseason", "qb_change", "opp_qb_change",
]
QB_FEATURES = ["qb_rating", "qb_delta", "opp_qb_rating"]
MARKET_FEATURES = ["mk_c", "mk_l"]   # valoración previa del mercado
