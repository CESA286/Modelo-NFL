"""Props de jugadores (QB, RB, WR/TE).

Para cada jugador y estadística se predice la media con un gradient boosting (pérdida
Poisson) usando solo información previa al partido:
  - uso y producción reciente del jugador (promedios exponenciales cortos y largos),
    participación en targets / acarreos,
  - volumen reciente del equipo,
  - lo que la defensa rival ha permitido a esa posición,
  - contexto de mercado: total implícito del equipo y spread.
La distribución alrededor de la media sale de errores reales fuera de muestra (walk-forward):
resultados de jugadores con proyección parecida, escalados a la proyección.
"""
from __future__ import annotations

import glob
import os

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .data import norm_team
from .roles import F_C, F_T, rol

STATS_URL = "https://github.com/nflverse/nflverse-data/releases/download/stats_player/stats_player_week_{year}.csv"
INJ_URL = "https://github.com/nflverse/nflverse-data/releases/download/injuries/injuries_{year}.csv"

BASE = ["completions", "attempts", "passing_yards", "passing_tds", "passing_interceptions",
        "carries", "rushing_yards", "rushing_tds", "targets", "receptions", "receiving_yards",
        "receiving_tds", "receiving_air_yards"]

# (grupo, estadística) -> (nombre en español, tipo)  tipo: yards | count | td | bin
PROPS = {
    ("QB", "passing_yards"): ("Yardas de pase", "yards"),
    ("QB", "completions"): ("Pases completos", "count"),
    ("QB", "attempts"): ("Pases intentados", "count"),
    ("QB", "passing_tds"): ("TD de pase", "td"),
    ("QB", "passing_interceptions"): ("Intercepciones", "td"),
    ("QB", "rushing_yards"): ("Yardas por tierra", "yards"),
    ("RB", "rushing_yards"): ("Yardas por tierra", "yards"),
    ("RB", "carries"): ("Acarreos", "count"),
    ("RB", "receptions"): ("Recepciones", "count"),
    ("RB", "receiving_yards"): ("Yardas por recepción", "yards"),
    ("RB", "anytd"): ("Anota TD", "bin"),
    ("WR", "receptions"): ("Recepciones", "count"),
    ("WR", "receiving_yards"): ("Yardas por recepción", "yards"),
    ("WR", "anytd"): ("Anota TD", "bin"),
}
# jugadores con línea real en las casas (los que se usan para calibrar)
TOP_N = {"QB": 1, "RB": 2, "WR": 4}
MIN_MERCADO = {("QB", "passing_yards"): 120, ("QB", "completions"): 12, ("QB", "attempts"): 18, ("QB", "passing_tds"): 0.6,
               ("QB", "rushing_yards"): 10, ("RB", "rushing_yards"): 25, ("RB", "carries"): 6, ("RB", "receptions"): 1.8,
               ("RB", "receiving_yards"): 12, ("WR", "receptions"): 2.2, ("WR", "receiving_yards"): 25}
# líneas con que se calibra, como fracción de la proyección (incluye las bajas tipo "30+")
FRACCIONES = (0.30, 0.45, 0.60, 0.75, 0.90, 1.05, 1.25)

# Clima: multiplicador de la proyección (2021-2026, contra partidos sin lluvia ni viento; confirmado en 2024-2026)
CLIMA_F = {("QB", "passing_yards"): {"lluvia": 0.88, "viento15": 0.90, "viento10": 0.97},
           ("QB", "completions"): {"lluvia": 0.91, "viento15": 0.92, "viento10": 0.99},
           ("WR", "receiving_yards"): {"lluvia": 0.83, "viento15": 0.88, "viento10": 0.97},
           ("WR", "receptions"): {"lluvia": 0.89, "viento15": 0.92, "viento10": 0.98}}


def factor_clima(c: dict | None, grp: str, stat: str) -> float:
    """Multiplicador por lluvia/viento del pronóstico (1.0 en techado, sin pronóstico o sin efecto probado).
    Lluvia y viento no se acumulan: se usa el efecto más fuerte."""
    t = CLIMA_F.get((grp, stat))
    if not t or not c or c.get("techo"):
        return 1.0
    f = 1.0
    if (c.get("lluvia_mm") or 0) >= 1.0 and (c.get("prob_lluvia") or 0) >= 60:
        f = min(f, t["lluvia"])
    v = c.get("viento") or 0
    if v >= 15:
        f = min(f, t["viento15"])
    elif v >= 10:
        f = min(f, t["viento10"])
    return f


QUANTS = np.round(np.arange(0.02, 0.99, 0.02), 2)


def group_of(pos: str) -> str | None:
    return {"QB": "QB", "RB": "RB", "FB": "RB", "WR": "WR", "TE": "WR"}.get(pos)


def download(years, dest):
    import urllib.request
    os.makedirs(dest, exist_ok=True)
    for y in years:
        fn = os.path.join(dest, f"stats_player_week_{y}.csv")
        if not os.path.exists(fn) or y >= pd.Timestamp.today().year:
            urllib.request.urlretrieve(STATS_URL.format(year=y), fn)
    y = max(years)
    urllib.request.urlretrieve(INJ_URL.format(year=y), os.path.join(dest, f"injuries_{y}.csv"))


def load_player_weeks(src: str) -> pd.DataFrame:
    fs = sorted(glob.glob(os.path.join(src, "stats_player_week_*.csv")))
    cols = ["player_id", "player_display_name", "position", "season", "week", "season_type", "game_id",
            "team", "opponent_team"] + BASE
    d = pd.concat([pd.read_csv(f, usecols=cols, low_memory=False) for f in fs], ignore_index=True)
    d["grp"] = d["position"].map(group_of)
    d = d[d["grp"].notna()].copy()
    d["team"] = norm_team(d["team"])
    d["opponent_team"] = norm_team(d["opponent_team"])
    d["anytd"] = ((d["rushing_tds"].fillna(0) + d["receiving_tds"].fillna(0)) > 0).astype(float)
    d["t"] = d["season"] * 30 + d["week"]
    return d


def _ewm(df, key, cols, hl):
    """Promedio exponencial PREVIO al partido (shift) por `key`."""
    s = df.sort_values("t")
    sh = s.groupby(key)[cols].shift(1)
    out = sh.groupby(s[key]).ewm(halflife=hl, ignore_na=True).mean()
    out = out.reset_index(level=0, drop=True)
    return out.reindex(df.index)


def build(pw: pd.DataFrame, games: pd.DataFrame, upcoming: pd.DataFrame | None = None) -> pd.DataFrame:
    """Tabla jugador-partido con features pre-partido. `upcoming`: filas a proyectar."""
    d = pd.concat([pw, upcoming], ignore_index=True) if upcoming is not None else pw.copy()
    # totales del equipo por partido (de los jugadores ofensivos)
    tm = pw.groupby(["game_id", "team"])[["attempts", "targets", "carries"]].sum().add_prefix("tm_").reset_index()
    d = d.merge(tm, on=["game_id", "team"], how="left")
    d["tgt_share"] = d["targets"] / d["tm_targets"]
    d["car_share"] = d["carries"] / d["tm_carries"]

    # ---- jugador
    pcols = BASE + ["anytd", "tgt_share", "car_share"]
    d = d.sort_values(["t", "player_id"]).reset_index(drop=True)
    e4 = _ewm(d, "player_id", pcols, 3).add_prefix("e4_")
    e12 = _ewm(d, "player_id", pcols, 12).add_prefix("e12_")
    d = pd.concat([d, e4, e12], axis=1)
    d["n_prev"] = d.sort_values("t").groupby("player_id").cumcount().reindex(d.index).clip(upper=40)

    # ---- partido / mercado
    g = games[["game_id", "season", "week", "home_team", "away_team", "spread_line", "total_line"]].copy()
    sides = []
    for side, other, sgn in (("home_team", "away_team", 1), ("away_team", "home_team", -1)):
        x = g.rename(columns={side: "team", other: "opp"})[["game_id", "season", "week", "team", "opp", "spread_line", "total_line"]].copy()
        x["is_home"] = int(sgn == 1)
        x["tm_spread"] = sgn * x["spread_line"]
        x["imp_total"] = (x["total_line"] + x["tm_spread"]) / 2
        sides.append(x)
    tg = pd.concat(sides, ignore_index=True)
    tg["t"] = tg["season"] * 30 + tg["week"]
    # volumen del equipo (secuencia por equipo, incluye partidos futuros)
    tg = tg.merge(tm, on=["game_id", "team"], how="left")
    tv = _ewm(tg, "team", ["tm_attempts", "tm_targets", "tm_carries"], 4).add_prefix("e_")
    tg = pd.concat([tg, tv], axis=1)
    # lo que permite la defensa (por grupo de posición)
    allow = pw.groupby(["game_id", "opponent_team", "grp"])[["passing_yards", "completions", "passing_tds",
                        "passing_interceptions", "rushing_yards", "carries", "receptions", "receiving_yards",
                        "targets", "anytd"]].sum().reset_index()
    allow = allow.pivot_table(index=["game_id", "opponent_team"], columns="grp").reset_index()
    allow.columns = ["game_id", "def"] + [f"al_{a}_{b}" for a, b in allow.columns[2:]]
    dg = tg[["game_id", "opp", "t"]].rename(columns={"opp": "def"}).merge(allow, on=["game_id", "def"], how="left")
    acols = [c for c in dg.columns if c.startswith("al_")]
    ea = _ewm(dg, "def", acols, 6).add_prefix("e_")
    dg = pd.concat([dg[["game_id", "def"]], ea], axis=1)
    tg = tg.merge(dg, left_on=["game_id", "opp"], right_on=["game_id", "def"], how="left").drop(columns="def")
    keep = ["game_id", "team", "opp", "is_home", "tm_spread", "imp_total"] + [c for c in tg.columns if c.startswith("e_")]
    d = d.drop(columns=[c for c in ["opp"] if c in d]).merge(tg[keep], on=["game_id", "team"], how="left")
    # si no hay línea, total implícito ≈ promedio de la liga
    d["imp_total"] = d["imp_total"].fillna(22.0)
    d["tm_spread"] = d["tm_spread"].fillna(0.0)
    return d


def feature_cols(d: pd.DataFrame, grp: str) -> list[str]:
    own = {"QB": ["completions", "attempts", "passing_yards", "passing_tds", "passing_interceptions",
                  "carries", "rushing_yards", "rushing_tds"],
           "RB": ["carries", "rushing_yards", "rushing_tds", "targets", "receptions", "receiving_yards",
                  "anytd", "car_share", "tgt_share"],
           "WR": ["targets", "receptions", "receiving_yards", "receiving_air_yards", "receiving_tds",
                  "anytd", "tgt_share"]}[grp]
    f = [f"e4_{c}" for c in own] + [f"e12_{c}" for c in own]
    f += ["n_prev", "is_home", "tm_spread", "imp_total", "e_tm_attempts", "e_tm_targets", "e_tm_carries"]
    f += [c for c in d.columns if c.startswith(f"e_al_") and c.endswith(f"_{grp}")]
    f += [c for c in EXTRA_FEATS.get(grp, []) if c in d.columns]
    return f


SEMILLAS = 5   # modelos que se promedian cuando el entrenamiento usa una muestra al azar


class _Promedio:
    """Promedio de varios modelos con semillas fijas: mismos datos -> misma proyección."""

    def __init__(self, modelos):
        self.modelos = modelos

    def predict(self, X):
        return np.mean([m.predict(X) for m in self.modelos], axis=0)

    def predict_proba(self, X):
        return np.mean([m.predict_proba(X) for m in self.modelos], axis=0)


class _Lineal:
    """Regresión lineal regularizada (logística si es sí/no). Nunca proyecta por debajo de casi cero."""

    def __init__(self, kind, X, y):
        m = LogisticRegression(C=0.01, max_iter=500) if kind == "bin" else RidgeCV(alphas=[30, 100, 300, 1000, 3000])
        self.m = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler(), m).fit(X, y)

    def predict(self, X):
        return np.clip(self.m.predict(X), 0.05, None)

    def predict_proba(self, X):
        return self.m.predict_proba(X)


def _fit(kind, X, y, grp=None):
    """QB: modelo lineal. RB y WR/TE: promedio del lineal y los árboles.
    Los árboles solos estaban sobreajustados: a un QB en racha lo proyectaban en 212 yardas y lanzaba 230.
    Prueba 27-dic-2026 (2021-2026): yardas de pase 59.7 -> 57.6 de error medio; mejora en las 6 props de QB, y en
    RB y WR/TE el promedio gana en 5 o 6 de 6 temporadas."""
    if grp == "QB":
        return _Lineal(kind, X, y)
    if grp in ("RB", "WR"):
        return _Promedio([_Lineal(kind, X, y), _arboles(kind, X, y)])
    return _arboles(kind, X, y)


def _arboles(kind, X, y):
    """Con más de 10,000 filas scikit-learn aparta una muestra al azar para saber cuándo parar, y la
    proyección cambiaba entre corridas (hasta 10 yardas). Se promedian 5 semillas fijas: en 2022-2026
    baja el error de WR/TE en las 5 temporadas y no empeora RB (prueba 26-dic-2026)."""
    a = dict(max_iter=250, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=80, l2_regularization=1.0)
    ms = []
    for z in range(SEMILLAS if len(X) > 10000 else 1):
        if kind == "bin":
            m = HistGradientBoostingClassifier(random_state=z, **a)
        else:
            m = HistGradientBoostingRegressor(loss="squared_error" if kind == "yards" else "poisson", random_state=z, **a)
        ms.append(m.fit(X, y))
    return _Promedio(ms)


def _pred(m, kind, X):
    return m.predict_proba(X)[:, 1] if kind == "bin" else m.predict(X)


def train_rows(d: pd.DataFrame, grp: str, stat: str, games: pd.DataFrame) -> pd.DataFrame:
    r = d[(d["grp"] == grp) & d[stat].notna() & (d["n_prev"] >= 2) & (d["season"] >= 2019)]
    if grp == "QB":  # solo QB titulares (según el calendario)
        st = pd.concat([games[["game_id", "home_qb_id"]].rename(columns={"home_qb_id": "qb"}),
                        games[["game_id", "away_qb_id"]].rename(columns={"away_qb_id": "qb"})])
        r = r.merge(st, left_on=["game_id", "player_id"], right_on=["game_id", "qb"]).drop(columns="qb")
    return r


def fit_all(d, games, eval_seasons=(2022, 2023, 2024, 2025), verbose=True):
    """Entrena cada prop; devuelve modelos finales, predicciones fuera de muestra y métricas."""
    models, oos, metrics = {}, {}, []
    for (grp, stat), (name, kind) in PROPS.items():
        r = train_rows(d, grp, stat, games)
        feats = feature_cols(d, grp) + [c for c in POR_PROP.get((grp, stat), []) if c in d]
        parts = []
        for s in eval_seasons:  # walk-forward: entrena con temporadas anteriores
            tr, te = r[r.season < s], r[r.season == s]
            m = _fit(kind, tr[feats], tr[stat], grp)
            parts.append(te.assign(pred=_pred(m, kind, te[feats])))
        o = pd.concat(parts)
        o["base"] = o[f"e4_{stat}"].fillna(o[stat].mean())
        rk = o.groupby(["game_id", "team"]).pred.rank(ascending=False, method="first")
        o["mkt"] = (rk <= TOP_N[grp]) & (o.pred >= MIN_MERCADO.get((grp, stat), 0))
        oos[(grp, stat)] = o[["pred", stat, "season", "base", "mkt"]].rename(columns={stat: "y"})
        models[(grp, stat)] = (_fit(kind, r[feats], r[stat], grp), feats, kind)
        base = o[f"e4_{stat}"].fillna(o[stat].mean())
        if kind == "bin":
            met = {"brier": float(np.mean((o.pred - o[stat]) ** 2)), "brier_base": float(np.mean((base - o[stat]) ** 2))}
        else:
            met = {"rmse": float(np.sqrt(np.mean((o.pred - o[stat]) ** 2))),
                   "rmse_base": float(np.sqrt(np.mean((base - o[stat]) ** 2))),
                   "mae": float(np.mean(abs(o.pred - o[stat]))), "mae_base": float(np.mean(abs(base - o[stat])))}
        met.update(grp=grp, stat=stat, nombre=name, n=len(o))
        metrics.append(met)
        if verbose:
            print(f"{grp:3} {stat:22} n={len(o):6}  " + "  ".join(f"{k}={v:.3f}" for k, v in met.items() if isinstance(v, float)))
    return models, oos, metrics


class PropDist:
    """Distribución condicional a la proyección, con errores fuera de muestra."""

    def __init__(self, oos: pd.DataFrame, kind: str, bw: float = 0.08):
        self.kind = kind
        o = oos[oos.pred > 0.01]
        self.lp = np.log(o.pred.to_numpy())
        self.pred = o.pred.to_numpy()
        self.y = o.y.to_numpy(float)
        self.bw = bw

    def _w(self, mu):
        w = np.exp(-0.5 * ((self.lp - np.log(max(mu, 0.01))) / self.bw) ** 2)
        return w / w.sum()

    def quantiles(self, mu):
        w = self._w(mu)
        v = self.y * mu / self.pred  # escala los resultados a esta proyección
        o = np.argsort(v)
        cw = np.cumsum(w[o])
        return np.interp(QUANTS, cw - w[o] / 2, v[o])

    def pmf(self, mu, scale=True, kmax=80):
        w = self._w(mu)
        v = np.round(self.y * mu / self.pred) if scale else self.y
        v = np.clip(v, 0, kmax).astype(int)
        p = np.bincount(v, weights=w, minlength=kmax + 1)
        last = np.nonzero(np.cumsum(p) < 0.9995)[0]
        n = (last.max() + 2) if len(last) else 1
        return p[: max(n, 2)]


def _logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def raw_over(D: PropDist, kind: str, mu: float, L: float):
    """(P(over), P(push)) sin calibrar."""
    if kind == "yards":
        q = D.quantiles(mu)
        return float(1 - np.interp(L, q, QUANTS, left=0.01, right=0.99)), 0.0
    pm = D.pmf(mu, scale=(kind == "count"))
    k = np.arange(len(pm))
    return float(pm[k > L].sum()), float(pm[k == L].sum())


def calibrate(oos: dict, sample=500, seed=0):
    """Platt por prop: logit(p') = a + b*logit(p). Se ajusta con varias líneas por jugador (del 30% al
    125% de su proyección) y solo con jugadores que tienen línea real. Antes se usaba una sola línea
    (el promedio reciente) con todos los jugadores y las líneas bajas salían 15-20 puntos por debajo
    de la realidad (prueba 26-dic-2026). Distribución construida sin la
    temporada evaluada. Devuelve {(grp, stat): (a, b)} y la tabla de calibración resultante."""
    from sklearn.linear_model import LogisticRegression
    cal, tables = {}, {}
    for key, o in oos.items():
        kind = PROPS[key][1]
        rows = []
        if kind == "bin":
            rows = list(zip(o.pred.to_numpy(), o.y.to_numpy() > 0.5))
        else:
            for s_ in sorted(o.season.unique()):
                tr, te = o[o.season != s_], o[o.season == s_]
                te = te[te.mkt] if te.mkt.any() else te
                te = te.sample(min(sample, len(te)), random_state=seed)
                D = PropDist(tr, kind)
                for r in te.itertuples():
                    lineas = (0.5, 1.5, 2.5) if kind == "td" else sorted({np.floor(f * r.pred) + 0.5 for f in FRACCIONES})
                    for L in lineas:
                        po, _ = raw_over(D, kind, r.pred, L)
                        rows.append((po, r.y > L))
        R = pd.DataFrame(rows, columns=["p", "y"])
        lr = LogisticRegression(C=1e6).fit(_logit(R.p.to_numpy()).reshape(-1, 1), R.y)
        a, b = float(lr.intercept_[0]), float(lr.coef_[0, 0])
        cal[key] = (a, b)
        R["pc"] = 1 / (1 + np.exp(-(a + b * _logit(R.p.to_numpy()))))
        R["bin"] = pd.cut(R.pc, [0, .3, .4, .5, .6, .7, 1])
        tables[key] = R.groupby("bin", observed=True).agg(p=("pc", "mean"), real=("y", "mean"), n=("y", "size")).reset_index(drop=True)
    return cal, tables


def candidates(pw: pd.DataFrame, games: pd.DataFrame, upcoming_games: pd.DataFrame, injuries: pd.DataFrame | None):
    """Jugadores a proyectar: QB titular, 2 RB y 4 WR/TE con más uso reciente de cada equipo."""
    rows = []
    # Estado de lesión POR SEMANA: un reporte solo vale para la semana en que se publicó.
    rep = {}
    if injuries is not None and len(injuries):
        inj = injuries.sort_values("week")
        for r in inj.itertuples():
            if isinstance(r.report_status, str):
                rep.setdefault(int(r.week), {})[r.gsis_id] = (r.report_status, r.report_primary_injury if isinstance(r.report_primary_injury, str) else "")
    last_t = pw.t.max()
    for gm in upcoming_games.itertuples():
        for team, opp, qb_id in ((gm.home_team, gm.away_team, gm.home_qb_id), (gm.away_team, gm.home_team, gm.away_qb_id)):
            tp = pw[(pw.team == team)]
            tgames = tp.drop_duplicates("game_id").sort_values("t").tail(3).game_id
            recent = tp[tp.game_id.isin(tgames)]
            g6 = tp.drop_duplicates("game_id").sort_values("t").tail(6).game_id
            rec6 = tp[tp.game_id.isin(g6)]
            sel = []
            # QB
            if not isinstance(qb_id, str):
                q = pw[(pw.team == team) & (pw.grp == "QB") & (pw.attempts.fillna(0) >= 10)].sort_values("t")
                qb_id = q.player_id.iloc[-1] if len(q) else None
            if qb_id is not None:
                sel.append((qb_id, "QB"))
            r = recent.groupby(["player_id", "grp"]).agg(car=("carries", "sum"), tgt=("targets", "sum")).reset_index()
            rb = r[r.grp == "RB"].assign(u=lambda x: x.car + 0.6 * x.tgt).sort_values("u", ascending=False)
            wr = r[r.grp == "WR"].sort_values("tgt", ascending=False)
            # uso POR PARTIDO jugado en los últimos 6 del equipo (no se castiga a quien se perdió juegos)
            r6 = rec6.groupby(["player_id", "grp"]).agg(car=("carries", "mean"), tgt=("targets", "mean"),
                                                       n=("game_id", "nunique")).reset_index()
            r6 = r6[r6.n >= 2]
            rb6 = r6[r6.grp == "RB"].assign(u=lambda x: x.car + 0.6 * x.tgt).sort_values("u", ascending=False)
            wr6 = r6[r6.grp == "WR"].sort_values("tgt", ascending=False)
            # los que no juegan no ocupan lugar: entra el siguiente con más uso
            no = {k for k, v in rep.get(int(gm.week), {}).items() if v[0] in ("Out", "Doubtful")}
            rb, wr, rb6, wr6 = (x[~x.player_id.isin(no)] for x in (rb, wr, rb6, wr6))
            seen = set()
            for p_, g_ in ([(p_, "RB") for p_ in rb.player_id.head(2)] + [(p_, "RB") for p_ in rb6.player_id.head(2)] +
                           [(p_, "WR") for p_ in wr.player_id.head(4)] + [(p_, "WR") for p_ in wr6.player_id.head(4)]):
                if p_ not in seen:
                    seen.add(p_); sel.append((p_, g_))
            for pid, grp in sel:
                info = pw[pw.player_id == pid].sort_values("t")
                if info.empty:
                    continue
                last = info.iloc[-1]
                wk = int(gm.week)
                st = rep.get(wk, {}).get(pid)
                if st and st[0] in ("Out", "Doubtful"):
                    continue  # descartado en el reporte de ESTA semana
                if st is None and rep.get(wk - 1, {}).get(pid, ("",))[0] == "Out" and wk not in rep:
                    st = ("Fuera la semana pasada", rep[wk - 1][pid][1])
                rows.append(dict(player_id=pid, player_display_name=last.player_display_name, position=last.position,
                                 grp=grp, season=gm.season, week=gm.week, game_id=gm.game_id, team=team,
                                 opponent_team=opp, t=gm.season * 30 + gm.week,
                                 estado=st[0] if st else None, lesion=st[1] if st else None))
    return pd.DataFrame(rows)


def save_trimmed(pw: pd.DataFrame, path: str):
    pw.drop(columns=["grp", "anytd", "t"]).to_csv(path, index=False)


def load_trimmed(path: str) -> pd.DataFrame:
    d = pd.read_csv(path, low_memory=False)
    d["grp"] = d["position"].map(group_of)
    d = d[d["grp"].notna()].copy()
    d["anytd"] = ((d["rushing_tds"].fillna(0) + d["receiving_tds"].fillna(0)) > 0).astype(float)
    d["t"] = d["season"] * 30 + d["week"]
    return d


def prop_probs(e, cal, L):
    """Igual que en la página: (P over, P under, P push) calibradas."""
    a, b = cal
    f = lambda p: 1 / (1 + np.exp(-(a + b * _logit(p))))
    if e["tipo"] == "yards":
        po, pp = float(1 - np.interp(L, e["q"], QUANTS, left=0.01, right=0.99)), 0.0
    else:
        pm = np.array(e["pmf"]); k = np.arange(len(pm))
        po, pp = float(pm[k > L].sum()), float(pm[k == L].sum())
    npp = max(1e-6, 1 - pp)
    qc = float(f(min(1.0, po / npp)))
    return qc * npp, (1 - qc) * npp, pp


def _default_line(e, cal, start):
    """Medio punto donde P(over) calibrada queda más cerca de 50%."""
    step = 1.0
    cands = [max(0.5, start + step * i) for i in range(-30, 31)]
    best = min(cands, key=lambda L: abs(prop_probs(e, cal, L)[0] - 0.5))
    return float(best)


def oracle_rmse(pw, grp, stat, seasons=(2022, 2025)):
    """Error de un 'oráculo' que conoce el promedio de TODA la temporada del jugador (con trampa).
    Sirve como referencia de cuánto ruido es imposible de predecir."""
    r = pw[(pw.grp == grp) & pw.season.between(*seasons)].copy()
    n = r.groupby(["player_id", "season"])[stat].transform("size")
    r = r[n >= 6]
    o = r.groupby(["player_id", "season"])[stat].transform("mean")
    return float(np.sqrt(np.mean((r[stat] - o) ** 2)))


ALLOW_COLS = ["passing_yards", "completions", "passing_tds", "passing_interceptions", "rushing_yards",
              "carries", "receptions", "receiving_yards", "targets", "anytd"]
# prop -> (estadística permitida por la defensa, etiqueta, ¿más alto = mejor defensa?)
MATCHUP = {
    ("QB", "passing_yards"): ("passing_yards", "yds de pase por partido", False),
    ("QB", "completions"): ("completions", "pases completos por partido", False),
    ("QB", "attempts"): ("completions", "pases completos por partido", False),
    ("QB", "passing_tds"): ("passing_tds", "TD de pase por partido", False),
    ("QB", "passing_interceptions"): ("passing_interceptions", "intercepciones logradas por partido", True),
    ("QB", "rushing_yards"): ("rushing_yards", "yds por tierra de QB por partido", False),
    ("RB", "rushing_yards"): ("rushing_yards", "yds por tierra a RB por partido", False),
    ("RB", "carries"): ("rushing_yards", "yds por tierra a RB por partido", False),
    ("RB", "receptions"): ("receptions", "recepciones de RB por partido", False),
    ("RB", "receiving_yards"): ("receiving_yards", "yds recibidas por RB por partido", False),
    ("RB", "anytd"): ("anytd", "RB que anotan por partido", False),
    ("WR", "receptions"): ("receptions", "recepciones de WR/TE por partido", False),
    ("WR", "receiving_yards"): ("receiving_yards", "yds recibidas por WR/TE por partido", False),
    ("WR", "anytd"): ("anytd", "WR/TE que anotan por partido", False),
}


def defense_table(pw: pd.DataFrame, half_life: float = 6.0) -> dict:
    """Lo que permite cada defensa a cada posición (promedio exponencial, temporada actual + anterior)
    y su ranking: #1 = la defensa que MENOS permite (la mejor), #32 = la que más permite."""
    allow = pw.groupby(["game_id", "opponent_team", "grp", "t"])[ALLOW_COLS].sum().reset_index()
    out = {}
    for grp in ("QB", "RB", "WR"):
        a = allow[allow.grp == grp].sort_values("t")
        val = a.groupby("opponent_team")[ALLOW_COLS].apply(lambda x: x.ewm(halflife=half_life).mean().iloc[-1])
        out[grp] = val
    return out


def _matchup(dt, grp, stat, opp):
    m = MATCHUP.get((grp, stat))
    if not m or grp not in dt or opp not in dt[grp].index:
        return None
    col, lab, higher_better = m
    v = dt[grp][col]
    rank = int(v.rank(ascending=not higher_better, method="min")[opp])
    return {"rank": rank, "val": round(float(v[opp]), 2), "lab": lab, "n": int(v.notna().sum())}


def ausentes(injuries: pd.DataFrame | None, season: int, week: int) -> set:
    """Quiénes no juegan esa semana: su reporte (Out/Doubtful) y el estatus del roster. Si todavía no sale el
    reporte de esa semana, los que estuvieron fuera la anterior. (Antes se tomaba el último reporte de cada
    jugador, de cualquier semana, y quien ya había regresado podía seguir contando como ausente.)"""
    if injuries is None or not len(injuries):
        return set()
    I = injuries[(injuries.season == season) & injuries.report_status.notna()]
    fuera = I.report_status.isin(["Out", "Doubtful"])
    hoy = set(I[fuera & (I.week == week)].gsis_id)
    oficial = I.practice_status.notna() if "practice_status" in I else I.week.notna()
    if not (oficial & (I.week == week)).any():
        hoy |= set(I[fuera & oficial & (I.week == week - 1)].gsis_id)
    return hoy


def activos_hoy(pw: pd.DataFrame, upcoming_games: pd.DataFrame, absent: dict, ex: pd.DataFrame | None = None,
                injuries: pd.DataFrame | None = None, roster: str = "data/roster_semanal_*.csv") -> dict:
    """{(game_id, team): jugadores que juegan}, con la misma regla de la prueba: los que jugaron el último partido
    del equipo o regresan hoy de una lesión, siguen en el roster activo y no están fuera en el reporte."""
    fs = sorted(glob.glob(roster))
    R = pd.read_csv(fs[-1], low_memory=False).dropna(subset=["gsis_id"]) if fs else None
    sem = sorted(R.week.unique()) if R is not None else []
    hoy = R[R.week == sem[-1]] if sem else None
    ant = R[R.week == sem[-2]] if len(sem) > 1 else None
    s = pw[["game_id", "team", "player_id", "t"]]
    con_jugadas = ex[ex.snap_pct > 0].groupby("game_id").player_id.apply(set).to_dict() if ex is not None else {}
    out = {}
    for g in upcoming_games.itertuples():
        t = g.season * 30 + g.week
        for team in (g.home_team, g.away_team):
            e = s[(s.team == team) & (s.t < t)]
            if e.empty:
                continue
            ult = e.sort_values("t").game_id.iloc[-1]
            act = set(hoy[(hoy.team == team) & (hoy.status == "ACT")].gsis_id) if hoy is not None else set(e[e.t >= t - 10].player_id)
            juega = set(e[e.game_id == ult].player_id) | con_jugadas.get(ult, set())
            # regresan: tenían uso con el equipo, no jugaron el último partido por lesión o reserva y hoy están disponibles
            prev = set(e[e.t >= t - 34].player_id) - juega
            fuera = set()
            if injuries is not None and len(injuries):
                fuera |= set(injuries[(injuries.season == g.season) & (injuries.week.isin([g.week - 1, g.week - 2]))
                                      & injuries.report_status.isin(["Out", "Doubtful"])].gsis_id)
            if ant is not None:
                fuera |= set(ant[(ant.team == team) & (ant.status != "ACT")].gsis_id)
            out[(g.game_id, team)] = ((juega | (prev & fuera)) & act) - absent.get(g.game_id, set())
    return out


def run_props(pw, games, upcoming_games, injuries, ex=None, proe=None, verbose=False, clima=None):
    """Entrena, calibra y proyecta. Devuelve (jugadores_por_partido, calibración, métricas)."""
    import warnings
    warnings.filterwarnings("ignore")
    if injuries is not None:
        injuries = apply_roster_status(apply_manual_out(injuries), upcoming_games)
    cand = candidates(pw, games, upcoming_games, injuries)
    d = build(pw, games, cand.drop(columns=["estado", "lesion"]))
    if ex is not None and proe is not None:
        absent = {g.game_id: ausentes(injuries, int(g.season), int(g.week)) for g in upcoming_games.itertuples()}
        d = add_extras(d, pw, ex, proe, absent)
        d = rol(pw, d, ex, activos_hoy(pw, upcoming_games, absent, ex, injuries))
    models, oos, metrics = fit_all(d, games, verbose=verbose)
    cal, tables = calibrate(oos)
    up = d[d[["game_id", "player_id"]].apply(tuple, axis=1).isin(set(zip(cand.game_id, cand.player_id))) & d["completions"].isna() & d["targets"].isna()]
    up = up.merge(cand[["game_id", "player_id", "estado", "lesion"]], on=["game_id", "player_id"], how="left")
    dists = {k: PropDist(o, PROPS[k][1]) for k, o in oos.items()}
    dt = defense_table(pw[pw.season >= pw.season.max() - 1])
    out = {}
    for r in up.itertuples(index=False):
        rd = r._asdict()
        props = []
        for (grp, stat), (name, kind) in PROPS.items():
            if grp != r.grp:
                continue
            if grp == "QB" and stat == "rushing_yards" and not (rd.get("e4_rushing_yards") or 0) >= 12:
                continue
            m, feats, _ = models[(grp, stat)]
            X = pd.DataFrame([{f: rd.get(f) for f in feats}])
            mu = float(_pred(m, kind, X)[0])
            fc = factor_clima((clima or {}).get(r.game_id), grp, stat)
            mu *= fc
            minimo = {"receiving_yards": 12, "receptions": 1.5, "rushing_yards": 12, "carries": 4, "anytd": 0.08}
            if mu < minimo.get(stat, 0):
                continue  # prop sin mercado real (jugador con poco uso)
            hist = pw[(pw.player_id == r.player_id)].sort_values("t").tail(5)[::-1]
            ult = [{"v": (int(h[stat]) if stat != "anytd" else int(h["anytd"])) if pd.notna(h[stat]) else None,
                    "rival": h["opponent_team"]} for _, h in hist.iterrows()]
            e = {"stat": stat, "nombre": name, "tipo": kind, "media": round(mu, 3), "cal": [round(x, 4) for x in cal[(grp, stat)]],
                 "ult": ult, "def": _matchup(dt, grp, stat, r.opponent_team)}
            if fc < 1:
                e["clima_f"] = fc
            if kind == "bin":
                e["p"] = round(mu, 4)
            elif kind == "yards":
                q = dists[(grp, stat)].quantiles(mu)
                e["q"] = [round(float(x), 1) for x in q]
                e["linea"] = _default_line(e, cal[(grp, stat)], np.floor(np.interp(0.5, QUANTS, q)) + 0.5)
            else:
                pm = dists[(grp, stat)].pmf(mu, scale=(kind == "count"))
                e["pmf"] = [round(float(x), 4) for x in pm]
                med = int(np.searchsorted(np.cumsum(pm), 0.5))
                e["linea"] = _default_line(e, cal[(grp, stat)], med + 0.5)
            props.append(e)
        if not props:
            continue
        pl = {"id": r.player_id, "nombre": r.player_display_name, "pos": r.position, "grp": r.grp, "rival": r.opponent_team,
              "estado": r.estado if isinstance(r.estado, str) else None,
              "lesion": r.lesion if isinstance(r.lesion, str) and r.lesion else None, "props": props}
        out.setdefault(r.game_id, {}).setdefault(r.team, []).append(pl)
    order = {"QB": 0, "RB": 1, "WR": 2}
    for g in out.values():
        for t in g:
            g[t].sort(key=lambda p: (order[p["grp"]], -p["props"][0]["media"]))
    calib = {f"{k[0]}_{k[1]}": v.round(3).values.tolist() for k, v in tables.items()}
    for m in metrics:
        if "rmse" in m:
            m["oraculo"] = oracle_rmse(pw, m["grp"], m["stat"])
    mets = [{k: (round(v, 3) if isinstance(v, float) else v) for k, v in m.items()} for m in metrics]
    return out, calib, mets


# ----------------------------------------------------------------------------- extras (v2)
SNAP_URL = "https://github.com/nflverse/nflverse-data/releases/download/snap_counts/snap_counts_{year}.csv"
PLAYERS_URL = "https://github.com/nflverse/nflverse-data/releases/download/players/players.csv"


def build_extras(pbp_dir: str, snaps_dir: str, players_csv: str, years):
    """Por jugador-partido: % de snaps ofensivos, targets y acarreos en zona roja.
    Por equipo-partido: pase sobre lo esperado (PROE) en situaciones neutrales."""
    ids = pd.read_csv(players_csv, usecols=["gsis_id", "pfr_id"], low_memory=False).dropna().drop_duplicates("pfr_id")
    pfr2g = dict(zip(ids.pfr_id, ids.gsis_id))
    sn = []
    for y in years:
        f = os.path.join(snaps_dir, f"snap_counts_{y}.csv")
        if os.path.exists(f):
            s = pd.read_csv(f, usecols=["game_id", "pfr_player_id", "offense_pct"])
            s["player_id"] = s.pfr_player_id.map(pfr2g)
            sn.append(s.dropna(subset=["player_id"])[["game_id", "player_id", "offense_pct"]])
    snaps = pd.concat(sn, ignore_index=True).rename(columns={"offense_pct": "snap_pct"}).drop_duplicates(["game_id", "player_id"])
    rz, proe = [], []
    cols = ["game_id", "posteam", "receiver_player_id", "rusher_player_id", "yardline_100", "pass_attempt",
            "rush_attempt", "pass_oe", "down", "wp", "two_point_attempt", "play_type"]
    for y in years:
        f = os.path.join(pbp_dir, f"play_by_play_{y}.csv.gz")
        if not os.path.exists(f):
            continue
        d = pd.read_csv(f, usecols=cols, low_memory=False)
        d = d[d.play_type.isin(["pass", "run"]) & (d.two_point_attempt != 1)]
        z = d[d.yardline_100 <= 20]
        t = z[z.pass_attempt == 1].groupby(["game_id", "receiver_player_id"]).size().rename("rz_tgt")
        c = z[z.rush_attempt == 1].groupby(["game_id", "rusher_player_id"]).size().rename("rz_car")
        t.index.names = c.index.names = ["game_id", "player_id"]
        rz.append(pd.concat([t, c], axis=1).fillna(0).reset_index())
        n = d[(d.wp.between(0.2, 0.8)) & (d.down <= 3) & d.pass_oe.notna()]
        proe.append(n.groupby(["game_id", "posteam"]).pass_oe.mean().rename("proe").reset_index().rename(columns={"posteam": "team"}))
    rz = pd.concat(rz, ignore_index=True)
    ex = snaps.merge(rz, on=["game_id", "player_id"], how="outer")
    proe = pd.concat(proe, ignore_index=True)
    proe["team"] = norm_team(proe["team"])
    return ex, proe


def vacated(pw: pd.DataFrame, rows: pd.DataFrame, absent_ids: set | dict | None = None) -> pd.DataFrame:
    """Targets/acarreos que dejan libres los compañeros que jugaron hace poco y no juegan hoy.
    Histórico: ausente = no aparece en el partido. Próximos partidos: ausente = Out/Doubtful."""
    share = pw.assign(ts=pw.targets / pw.groupby(["game_id", "team"]).targets.transform("sum"),
                      cs=pw.carries / pw.groupby(["game_id", "team"]).carries.transform("sum"))
    tg = rows[["game_id", "team", "t"]].drop_duplicates(["game_id", "team"]).sort_values("t")
    hist = share[["game_id", "team", "t", "player_id", "ts", "cs"]]
    out = []
    for team, g in tg.groupby("team"):
        h = hist[hist.team == team]
        played = h.groupby("game_id").player_id.apply(set).to_dict()
        tgames = h.drop_duplicates("game_id").sort_values("t")
        for r in g.itertuples():
            prev = tgames[tgames.t < r.t].tail(2).game_id
            rec = h[h.game_id.isin(prev)].groupby("player_id")[["ts", "cs"]].mean()
            if r.game_id in played:
                gone = rec.index.difference(list(played[r.game_id]))
            else:
                aus = absent_ids.get(r.game_id, set()) if isinstance(absent_ids, dict) else absent_ids
                gone = rec.index.intersection(list(aus or []))
            ts, cs = rec.loc[gone, "ts"], rec.loc[gone, "cs"]
            out.append((r.game_id, team, float(ts[ts >= 0.08].clip(0, 0.5).sum()), float(cs[cs >= 0.10].clip(0, 0.8).sum())))
    return pd.DataFrame(out, columns=["game_id", "team", "vac_tgt", "vac_car"])


def add_extras(d: pd.DataFrame, pw: pd.DataFrame, ex: pd.DataFrame, proe: pd.DataFrame, absent_ids=None) -> pd.DataFrame:
    d = d.merge(ex, on=["game_id", "player_id"], how="left")
    # en el histórico, un jugador que aparece sin snaps registrados en zona roja tuvo 0
    hist = d.game_id.isin(set(pw.game_id))
    d.loc[hist, ["rz_tgt", "rz_car"]] = d.loc[hist, ["rz_tgt", "rz_car"]].fillna(0)
    ecols = ["snap_pct", "rz_tgt", "rz_car"]
    d = pd.concat([d, _ewm(d, "player_id", ecols, 3).add_prefix("e4_"), _ewm(d, "player_id", ecols, 12).add_prefix("e12_")], axis=1)
    # PROE del equipo (promedio exponencial previo)
    tg = d[["game_id", "team", "t"]].drop_duplicates(["game_id", "team"]).merge(proe, on=["game_id", "team"], how="left")
    tg = pd.concat([tg, _ewm(tg, "team", ["proe"], 5).add_prefix("e_")], axis=1)[["game_id", "team", "e_proe"]]
    d = d.merge(tg, on=["game_id", "team"], how="left")
    d = d.merge(vacated(pw, d, absent_ids), on=["game_id", "team"], how="left")
    return ultimos_snaps(d, ex)


def ultimos_snaps(d: pd.DataFrame, ex: pd.DataFrame) -> pd.DataFrame:
    """% de jugadas en el último partido (us), en los últimos dos (us2) y su cambio contra el promedio (ds)."""
    h = ex.loc[ex.snap_pct > 0, ["game_id", "player_id", "snap_pct"]].drop_duplicates(["game_id", "player_id"])
    h["t"] = h.game_id.str[:4].astype(int) * 30 + h.game_id.str[5:7].astype(int)
    h = h.sort_values(["player_id", "t"])
    h["us"] = h.snap_pct
    h["us2"] = h.groupby("player_id").snap_pct.transform(lambda x: x.rolling(2, min_periods=1).mean())
    a = d[["player_id", "t"]].assign(i=np.arange(len(d))).sort_values("t")
    a = pd.merge_asof(a, h[["player_id", "t", "us", "us2"]].sort_values("t"), on="t", by="player_id",
                      allow_exact_matches=False, tolerance=40).sort_values("i")
    d = d.assign(us=a.us.to_numpy(), us2=a.us2.to_numpy())
    d["ds"] = d.us - d.e4_snap_pct
    return d


# Solo donde la prueba mejoró (27-dic-2026, 2021-2026): recepciones de RB 1.267 -> 1.262 de error medio (5 de 6
# temporadas) y yardas de recepción de RB 12.25 -> 12.20 (6 de 6). En WR/TE, yardas por tierra y TD no hubo mejora clara.
POR_PROP = {("RB", "receptions"): ["us", "us2", "ds"], ("RB", "receiving_yards"): ["us", "us2", "ds"]}


EXTRA_FEATS = {"QB": ["e_proe", "vac_tgt"],
               "RB": ["e4_snap_pct", "e12_snap_pct", "e4_rz_car", "e12_rz_car", "e4_rz_tgt", "e_proe", "vac_tgt", "vac_car"] + F_T + F_C,
               "WR": ["e4_snap_pct", "e12_snap_pct", "e4_rz_tgt", "e12_rz_tgt", "e_proe", "vac_tgt"] + F_T}


# ----------------------------------------------------------------------------- bajas (roster y manuales)
import json as _json
import os as _os
import re as _re


def apply_manual_out(injuries: pd.DataFrame, path: str = "config/bajas_manual.json") -> pd.DataFrame:
    """Agrega como 'Out' a jugadores que se sabe que no juegan y el reporte aún no refleja.
    Formato: {"2026_14": [["gsis_id", "Nombre"], ...], "rol_nuevo": {...}}"""
    if not _os.path.exists(path):
        return injuries
    cfg = _json.load(open(path))
    rows = []
    for k, lst in cfg.items():
        if not _re.fullmatch(r"\d{4}_\d+", k):
            continue
        yr, wk = map(int, k.split("_"))
        for pid, name in lst:
            rows.append({"season": yr, "week": wk, "gsis_id": pid, "full_name": name,
                         "report_status": "Out", "report_primary_injury": "baja confirmada"})
    if not rows:
        return injuries
    return pd.concat([injuries, pd.DataFrame(rows)], ignore_index=True)


def roster_latest(path: str | None = None) -> pd.DataFrame | None:
    import glob
    fs = sorted(glob.glob(path or "data/roster_semanal_*.csv"))
    if not fs:
        return None
    R = pd.read_csv(fs[-1], low_memory=False)
    R = R[R.week == R.week.max()]
    return R[["gsis_id", "team", "status", "full_name", "position"]].dropna(subset=["gsis_id"])


def apply_roster_status(injuries: pd.DataFrame, upcoming_games: pd.DataFrame) -> pd.DataFrame:
    """Jugadores cuyo último estatus en el roster no es ACT (IR, reserva, cortado, etc.) => Out."""
    R = roster_latest()
    if R is None or upcoming_games is None or not len(upcoming_games):
        return injuries
    bad = R[R.status != "ACT"]
    lab = {"RES": "lista de lesionados/reserva", "INA": "inactivo", "CUT": "cortado", "TRT": "traspasado",
           "DEV": "practice squad"}
    rows = []
    for s, w in upcoming_games[["season", "week"]].drop_duplicates().itertuples(index=False):
        for r in bad.itertuples():
            rows.append({"season": s, "week": int(w), "gsis_id": r.gsis_id, "full_name": r.full_name,
                         "report_status": "Out", "report_primary_injury": lab.get(r.status, r.status)})
    if not rows:
        return injuries
    return pd.concat([injuries, pd.DataFrame(rows)], ignore_index=True)


def drop_moved(props: dict) -> tuple[dict, list]:
    """Quita jugadores cuyo equipo actual (roster) ya no es el del partido."""
    R = roster_latest()
    if R is None or not props:
        return props, []
    team = dict(zip(R.gsis_id, R.team))
    quitados = []
    for gid, tm in props.items():
        for t in list(tm):
            keep = []
            for p in tm[t]:
                cur = team.get(p["id"])
                if cur is not None and cur != t:
                    quitados.append((p["nombre"], t, "→", cur))
                else:
                    keep.append(p)
            tm[t] = keep
    return props, quitados


def apply_rol_nuevo(props: dict, path: str = "config/bajas_manual.json") -> dict:
    """Marca jugadores con rol nuevo (p. ej. nuevo titular): la página no los cuenta como valor.
    Formato: {"rol_nuevo": {"2026_14": [["gsis_id", "Nombre", "motivo"], ...]}}"""
    if not props or not _os.path.exists(path):
        return props
    rn = _json.load(open(path)).get("rol_nuevo", {})
    for gid, tm in props.items():
        wk = "_".join(gid.split("_")[:2])
        marks = {x[0]: (x[2] if len(x) > 2 else "nuevo titular") for x in rn.get(wk, [])}
        for lst in tm.values():
            for p in lst:
                if p["id"] in marks:
                    p["rol_nuevo"] = marks[p["id"]]
    return props
