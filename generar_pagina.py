"""Genera la página web (un solo HTML autocontenido) con las predicciones y el backtest.

Uso:  python generar_pagina.py                # próximas 2 semanas pendientes
      python generar_pagina.py --semanas 2
Salida: web/modelo_nfl.html  (ábrelo en el navegador; no necesita servidor)
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd

from backtest import LINE_COLS, get_long
from nflmodel.data import load_games
from nflmodel.model import NFLModel

TEAMS_URL = "https://github.com/nflverse/nfldata/raw/master/data/teams.csv"
COLORS_URL = "https://github.com/nflverse/nfldata/raw/master/data/teamcolors.csv"


def dist_json(d):
    keep = np.abs(d.mult - 1) > 1e-6
    return {"k0": int(d.k[0]), "n": int(len(d.k)), "sigma": round(d.sigma, 4),
            "mult": [round(float(x), 4) for x in d.mult]}


def clean(v):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return None
    if isinstance(v, (np.floating,)):
        return None if np.isnan(v) else round(float(v), 3)
    if isinstance(v, (np.integer,)):
        return int(v)
    return v


def team_info():
    try:
        t = pd.read_csv("data/teams.csv")
    except FileNotFoundError:
        t = pd.read_csv(TEAMS_URL)
        t.to_csv("data/teams.csv", index=False)
    try:
        c = pd.read_csv("data/teamcolors.csv")
    except FileNotFoundError:
        c = pd.read_csv(COLORS_URL)
        c.to_csv("data/teamcolors.csv", index=False)
    t = t[t.season == t.season.max()][["team", "full", "nickname"]]
    t = t.merge(c[["team", "color", "color2"]], on="team", how="left")
    return {r.team: {"nombre": r.full, "apodo": r.nickname, "color": r.color, "color2": r.color2}
            for r in t.itertuples()}


def team_table(long, t_now):
    """Ratings vigentes por equipo. Ataque = coeficiente ofensivo en la fila del equipo;
    defensa = coeficiente defensivo en la fila de su RIVAL (mismo partido)."""
    d = long[(long.t <= t_now) & long.r_points.notna()]
    last = d.sort_values("t").groupby("team").tail(1)
    rows = []
    for r in last.itertuples():
        opp_row = d[(d.game_id == r.game_id) & (d.team == r.opp)].iloc[0]
        rows.append({
            "team": r.team,
            "of": r.r_off_points, "de": -opp_row.r_def_points,
            "of_epa": r.r_off_off_epa, "de_epa": -opp_row.r_def_off_epa,
            "of_pass": r.r_off_pass_epa, "de_pass": -opp_row.r_def_pass_epa,
            "of_rush": r.r_off_rush_epa, "de_rush": -opp_row.r_def_rush_epa,
            "qb": r.qb, "qb_rating": getattr(r, "qb_rating", np.nan),
        })
    tt = pd.DataFrame(rows).set_index("team")
    tt["net"] = tt["of"] + tt["de"]
    for c in ["of_epa", "de_epa", "of_pass", "de_pass", "of_rush", "de_rush", "net", "qb_rating"]:
        tt[f"rk_{c}"] = tt[c].rank(ascending=False, method="min").astype(int)
    return tt


def ratings(tt, teams, games=None, season=None, before=None):
    out = []
    for team, r in tt.sort_values("net", ascending=False).iterrows():
        if team not in teams:
            continue
        recs = season_stats(games, team, season, before) if games is not None else {}
        out.append({"rec": recs.get("rec"), "rec_casa": recs.get("rec_casa"), "rec_fuera": recs.get("rec_fuera"),
                    "team": team, "of": round(r["of"], 2), "de": round(r["de"], 2), "net": round(r["net"], 2),
                    "epa_of": round(r.of_epa, 3), "epa_de": round(r.de_epa, 3),
                    "qb": clean(r.qb), "qb_rating": clean(round(r.qb_rating, 3))})
    return out


def season_stats(games, team, season, before):
    """Récord, ATS, O/U, puntos y últimos 3 de la temporada antes de `before`."""
    g = games[(games.season == season) & games.home_score.notna() & (games.gameday < before) &
              ((games.home_team == team) | (games.away_team == team))].sort_values("gameday")
    w = l = t = aw = al = ap = ov = un = op = 0
    hw = hl = ht = vw = vl = vt = 0
    pf = pa = 0
    last = []
    for r in g.itertuples():
        home = r.home_team == team
        f, a = (r.home_score, r.away_score) if home else (r.away_score, r.home_score)
        pf += f; pa += a
        w += f > a; l += f < a; t += f == a
        if home and r.location == "Home":
            hw += f > a; hl += f < a; ht += f == a
        elif not home:
            vw += f > a; vl += f < a; vt += f == a
        if pd.notna(r.spread_line):
            m = (f - a) - (r.spread_line if home else -r.spread_line)
            aw += m > 0; al += m < 0; ap += m == 0
        if pd.notna(r.total_line):
            x = f + a - r.total_line
            ov += x > 0; un += x < 0; op += x == 0
        last.append({"r": "G" if f > a else "P" if f < a else "E", "s": f"{int(f)}-{int(a)}",
                     "rival": r.away_team if home else r.home_team, "casa": bool(home)})
    n = len(g)
    fmt = lambda a, b, c: f"{a}-{b}" + (f"-{c}" if c else "")
    return {"n": n, "rec": fmt(w, l, t), "rec_casa": fmt(hw, hl, ht), "rec_fuera": fmt(vw, vl, vt), "ats": fmt(aw, al, ap), "ou": fmt(ov, un, op),
            "ov": int(ov), "ats_w": int(aw), "pf": float(np.floor(pf / n * 10 + 0.5) / 10) if n else None,
            "pa": float(np.floor(pa / n * 10 + 0.5) / 10) if n else None, "ult": last[-3:][::-1]}


def recent(games, team, before, n, venue=None):
    """Últimos n partidos del equipo antes de `before` (cualquier temporada).
    venue: 'local', 'visita' o None. Incluye si cubrió el spread."""
    g = games[games.home_score.notna() & (games.gameday < before)]
    if venue == "local":
        g = g[g.home_team == team]
    elif venue == "visita":
        g = g[g.away_team == team]
    else:
        g = g[(g.home_team == team) | (g.away_team == team)]
    out = []
    for r in g.sort_values("gameday").tail(n)[::-1].itertuples():
        home = r.home_team == team
        f, a = (r.home_score, r.away_score) if home else (r.away_score, r.home_score)
        ats = None
        if pd.notna(r.spread_line):
            m = (f - a) - (r.spread_line if home else -r.spread_line)
            ats = "C" if m > 0 else "N" if m < 0 else "E"
        out.append({"r": "G" if f > a else "P" if f < a else "E", "s": f"{int(f)}-{int(a)}",
                    "rival": r.away_team if home else r.home_team, "casa": bool(home), "temp": int(r.season),
                    "fecha": pd.Timestamp(r.gameday).strftime("%Y-%m-%d"), "po": bool(r.game_type != "REG"),
                    "sem": int(r.week), "ats": ats,
                    "linea": float(-r.spread_line if home else r.spread_line) if pd.notna(r.spread_line) else None})
    return out


_SIT = {}
def sit_table(games, season, before):
    """Datos de situación de la temporada para los 32 equipos con los partidos jugados antes de `before`,
    con el lugar de cada uno (#1 = el mejor). Ataque = lo que hace el equipo; defensa = lo que permite."""
    key = (season, str(before)[:10])
    if key in _SIT:
        return _SIT[key]
    if not os.path.exists("data/team_sit.csv"):
        _SIT[key] = None
        return None
    d = pd.read_csv("data/team_sit.csv")
    ids = set(games[(games.season == season) & (games.gameday < before) & games.home_score.notna()].game_id)
    d = d[d.game_id.isin(ids)]
    if d.empty:
        _SIT[key] = None
        return None
    o = d.groupby("team").sum(numeric_only=True)
    df = d.groupby("opp").sum(numeric_only=True)          # lo que permitió cada defensa
    n = d.groupby("team").size()
    T = pd.DataFrame({
        "zr_of": o.zr_td / o.zr_series.replace(0, np.nan), "zr_de": df.zr_td / df.zr_series.replace(0, np.nan),
        "ter_of": o.ter_conv / o.ter_int.replace(0, np.nan), "ter_de": df.ter_conv / df.ter_int.replace(0, np.nan),
        "pd_of": o.primeros / n, "pd_de": df.primeros / n,
        "ypj_of": o.yardas / o.jugadas, "ypj_de": df.yardas / df.jugadas,
        "sk_de": df.sacks / n, "sk_of": o.sacks / n,          # sacks hechos por la defensa / recibidos por el ataque
        "rec": df.perdidas, "perd": o.perdidas,
    })
    T["dif"] = T.rec - T.perd
    mayor = ["zr_of", "ter_of", "pd_of", "ypj_of", "sk_de", "rec", "dif"]   # en estas, más es mejor
    for c in T.columns:
        if c in ("perd",) or c in mayor or c.endswith("_de") or c == "sk_of":
            asc = c not in mayor
            T["rk_" + c] = T[c].rank(ascending=asc, method="min")
    _SIT[key] = T
    return T


def sit_stats(games, team, season, before):
    T = sit_table(games, season, before)
    if T is None or team not in T.index:
        return None
    r = T.loc[team]
    out = {}
    for c in ["zr_of", "zr_de", "ter_of", "ter_de", "pd_of", "pd_de", "ypj_of", "ypj_de", "sk_de", "sk_of", "rec", "perd", "dif"]:
        v = r[c]
        out[c] = None if pd.isna(v) else round(float(v), 3)
        if "rk_" + c in T:
            out["rk_" + c] = None if pd.isna(r["rk_" + c]) else int(r["rk_" + c])
    return out


_STD = {}
def standings(games, season, before):
    """Clasificación de la temporada regular con los partidos jugados antes de `before`.
    Lugar en la conferencia aproximado como la NFL (líderes de división 1-4, luego los mejores récords),
    desempatando solo por % de victorias y diferencia de puntos (no por los desempates oficiales)."""
    key = (season, str(before)[:10])
    if key in _STD:
        return _STD[key]
    if not os.path.exists("data/teams_logos.csv"):
        _STD[key] = None
        return None
    tl = pd.read_csv("data/teams_logos.csv").set_index("team_abbr")
    sg = games[(games.season == season) & (games.game_type == "REG")]
    teams = sorted(set(sg.home_team) | set(sg.away_team))
    if not teams or any(t not in tl.index for t in teams):
        _STD[key] = None
        return None
    div = {t: tl.loc[t, "team_division"] for t in teams}
    played = sg[sg.home_score.notna() & (sg.gameday < before)].sort_values("gameday")
    R = {t: dict(team=t, w=0, l=0, t=0, pf=0, pa=0, dw=0, dl=0, dt=0, res=[]) for t in teams}
    for g in played.itertuples():
        for tm, op, f, a in ((g.home_team, g.away_team, g.home_score, g.away_score), (g.away_team, g.home_team, g.away_score, g.home_score)):
            r = R[tm]; r["pf"] += int(f); r["pa"] += int(a)
            k = "w" if f > a else "l" if f < a else "t"
            r[k] += 1; r["res"].append("G" if k == "w" else "P" if k == "l" else "E")
            if div[op] == div[tm]:
                r["d" + k] += 1
    for r in R.values():
        n = r["w"] + r["l"] + r["t"]
        r["pct"] = round((r["w"] + r["t"] / 2) / n, 3) if n else 0.0
        st = ""
        if r["res"]:
            last = r["res"][-1]; c = 0
            for x in reversed(r["res"]):
                if x != last: break
                c += 1
            st = f"{last}{c}"
        r["racha"] = st; del r["res"]
        r["div"] = div[r["team"]]; r["conf"] = r["div"].split()[0]
    orden = lambda r: (-r["pct"], -(r["pf"] - r["pa"]), -r["pf"])
    for conf in ("AFC", "NFC"):
        C = [r for r in R.values() if r["conf"] == conf]
        lideres = []
        for d in sorted({r["div"] for r in C}):
            D = sorted([r for r in C if r["div"] == d], key=orden)
            lideres.append(D[0]["team"])
        sem = sorted([R[t] for t in lideres], key=orden) + sorted([r for r in C if r["team"] not in lideres], key=orden)
        for i, r in enumerate(sem, 1):
            r["seed"] = i
    _STD[key] = R
    return R


def clasif_for(games, season, before, teams):
    R = standings(games, season, before)
    if not R:
        return None
    out = []
    for d in dict.fromkeys(R[t]["div"] for t in teams if t in R):
        filas = sorted([r for r in R.values() if r["div"] == d], key=lambda r: (-r["pct"], -(r["pf"] - r["pa"]), -r["pf"]))
        out.append({"nombre": d, "filas": [{k: r[k] for k in ("team", "w", "l", "t", "pct", "pf", "pa", "dw", "dl", "dt", "racha", "seed")} for r in filas]})
    return out


def h2h(games, a, b, before, n=10):
    g = games[games.home_score.notna() & (games.gameday < before) &
              (((games.home_team == a) & (games.away_team == b)) | ((games.home_team == b) & (games.away_team == a)))]
    g = g.sort_values("gameday").tail(n)[::-1]
    return [{"temp": int(r.season), "local": r.home_team, "visita": r.away_team, "sem": int(r.week),
             "fecha": pd.Timestamp(r.gameday).strftime("%Y-%m-%d"), "po": bool(r.game_type != "REG"),
             "linea": float(r.spread_line) if pd.notna(r.spread_line) else None,
             "pl": int(r.home_score), "pv": int(r.away_score)} for r in g.itertuples()]


def notes_for(g, side, row, opp_row, tt, nick, prev_qb):
    team, opp = row.team, row.opp
    N = []
    if pd.notna(row.qb_delta) and abs(row.qb_delta) > 1e-6 and prev_qb:
        sign = "mejora" if row.qb_delta > 0 else "baja"
        N.append(f"Cambio de QB en {nick(team)}: {row.qb} por {prev_qb} ({sign} de {abs(row.qb_delta):.3f} EPA/dropback según el rating).")
    if row.rest >= 12:
        N.append(f"{nick(team)} viene de semana bye ({int(row.rest)} días de descanso).")
    elif row.rest <= 5:
        N.append(f"{nick(team)} juega con descanso corto ({int(row.rest)} días).")
    if team in tt.index and opp in tt.index:
        a, d = tt.loc[team], tt.loc[opp]
        if a.rk_of_pass <= 8 and d.rk_de_pass >= 23:
            N.append(f"Ventaja aérea: ataque de pase de {nick(team)} (#{a.rk_of_pass}) contra la defensa de pase de {nick(opp)} (#{d.rk_de_pass}).")
        if a.rk_of_rush <= 8 and d.rk_de_rush >= 23:
            N.append(f"Ventaja terrestre: carrera de {nick(team)} (#{a.rk_of_rush}) contra la defensa contra la carrera de {nick(opp)} (#{d.rk_de_rush}).")
        if a.rk_of_epa >= 25 and d.rk_de_epa <= 8:
            N.append(f"Choque difícil: ataque de {nick(team)} (#{a.rk_of_epa} en EPA) contra la defensa de {nick(opp)} (#{d.rk_de_epa}).")
    return N


def backtest_summary():
    if not os.path.exists("data/backtest_apuestas.csv"):
        return None
    B = pd.read_csv("data/backtest_apuestas.csv")
    T = pd.read_csv("data/backtest_partidos.csv").dropna(subset=["spread_line", "total_line"])
    B = B.merge(T[["game_id", "bt_season"]], on="game_id")
    mk = []
    for m, g in B.groupby("market"):
        row = {"mercado": m}
        for th in (0, 0.03, 0.06, 0.10):
            s = g[g.ev >= th]
            row[f"ev{int(th*100)}"] = {"n": int(len(s)), "roi": round(float(s.profit.mean()), 4) if len(s) else None,
                                      "win": round(float(s[~s.push].won.mean()), 4) if len(s) else None}
        mk.append(row)
    sel = B[B.ev >= 0.03]
    por = sel.groupby(["bt_season", "market"]).profit.agg(["count", "sum"]).reset_index()
    seasons = sorted(T.bt_season.unique())
    temp = []
    for s in seasons:
        x = por[por.bt_season == s]
        temp.append({"temporada": int(s), "n": int(x["count"].sum()), "unidades": round(float(x["sum"].sum()), 2),
                     "spread": round(float(x[x.market == "spread"]["sum"].sum()), 2)})
    mg = T.home_score - T.away_score
    tot = T.home_score + T.away_score
    played = T[mg != 0]
    hw = (played.home_score > played.away_score).astype(int)
    met = {
        "partidos": int(len(T)), "desde": int(min(seasons)), "hasta": int(max(seasons)),
        "acierto_modelo": round(float(((played.p_home_win > .5) == hw).mean()), 4),
        "acierto_mercado": round(float(((played.spread_line > 0) == hw).mean()), 4),
        "brier_modelo": round(float(((played.p_home_win - hw) ** 2).mean()), 4),
        "mae_margen_modelo": round(float((mg - T.pred_margin).abs().mean()), 2),
        "mae_margen_mercado": round(float((mg - T.spread_line).abs().mean()), 2),
        "mae_total_modelo": round(float((tot - T.pred_total).abs().mean()), 2),
        "mae_total_mercado": round(float((tot - T.total_line).abs().mean()), 2),
    }
    ml = played.dropna(subset=["home_moneyline", "away_moneyline"])
    imp = lambda o: np.where(o > 0, 100 / (o + 100), -o / (-o + 100))
    pm = imp(ml.home_moneyline) / (imp(ml.home_moneyline) + imp(ml.away_moneyline))
    met["brier_mercado"] = round(float(((pm - (ml.home_score > ml.away_score)) ** 2).mean()), 4)
    return {"metricas": met, "mercados": mk, "temporadas": temp}


def analisis_historico():
    """Constantes del backtest walk-forward 2012-2025 (líneas de cierre, modo mercado)."""
    if not os.path.exists("data/backtest_partidos.csv"):
        return None
    T = pd.read_csv("data/backtest_partidos.csv").dropna(subset=["spread_line", "total_line"])
    T["margin"] = T.home_score - T.away_score
    T["tot"] = T.home_score + T.away_score
    rate = lambda s: {"n": int(s.notna().sum()), "pct": round(float(s.mean()), 4) if s.notna().any() else None}
    out = {"desde": int(T.bt_season.min()), "hasta": int(T.bt_season.max())}
    # ganador por confianza
    m = T[T.margin != 0].copy()
    m["pick_home"] = m.p_home_win >= 0.5
    m["p"] = np.where(m.pick_home, m.p_home_win, 1 - m.p_home_win)
    m["won"] = np.where(m.pick_home, m.margin > 0, m.margin < 0).astype(float)
    edges = [0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 1.0001]
    m["b"] = pd.cut(m.p, edges, right=False)
    out["ml_conf"] = [{"lo": float(b.left), "hi": float(min(b.right, 1)), "n": int(len(g)), "p": round(float(g.p.mean()), 4),
                       "real": round(float(g.won.mean()), 4)} for b, g in m.groupby("b", observed=True)]
    m70 = m[m.p >= 0.7]
    out["ml70"] = {"n": int(len(m70)), "ganados": int(m70.won.sum()), "p": round(float(m70.p.mean()), 4)}
    m["lb"] = pd.cut(m.spread_line.abs(), [0, 3.01, 7.01, 99], labels=["≤3", "3.5–7", "7.5+"])
    out["ml_linea"] = [{"cat": str(k), **rate(g.won), "p": round(float(g.p.mean()), 4)} for k, g in m.groupby("lb", observed=True)]
    out["ml_sede"] = [{"cat": "local" if k else "visitante", **rate(g.won)} for k, g in m.groupby("pick_home")]
    # spread por diferencia (proyección pura vs línea)
    d = T.pred_margin - T.spread_line
    x = np.where(d > 0, T.margin - T.spread_line, T.spread_line - T.margin)
    cv = pd.Series(np.where(x > 0, 1.0, np.where(x < 0, 0.0, np.nan)))
    bins = [0, 1, 2, 3, 4, 99]
    lab = ["0–1", "1–2", "2–3", "3–4", "4+"]
    db = pd.cut(d.abs().values, bins, right=False, labels=lab)
    out["sp_dif"] = [{"cat": c, **rate(cv[db == c])} for c in lab]
    dt = T.pred_total - T.total_line
    y = np.where(dt > 0, T.tot - T.total_line, T.total_line - T.tot)
    ov = pd.Series(np.where(y > 0, 1.0, np.where(y < 0, 0.0, np.nan)))
    tb = pd.cut(dt.abs().values, bins, right=False, labels=lab)
    out["tot_dif"] = [{"cat": c, **rate(ov[tb == c])} for c in lab]
    out["tot_lado"] = [{"cat": "elige Over", **rate(ov[(dt > 0).values])}, {"cat": "elige Under", **rate(ov[(dt <= 0).values])}]
    fase = pd.cut(T.week.values, [0, 4, 9, 13, 18, 30], labels=["Semanas 1–4", "5–9", "10–13", "14–18", "Playoffs"])
    out["sp_fase"] = [{"cat": c, **rate(cv[fase == c])} for c in ["Semanas 1–4", "5–9", "10–13", "14–18", "Playoffs"]]
    # apuestas con valor por mercado
    if os.path.exists("data/backtest_apuestas.csv"):
        B = pd.read_csv("data/backtest_apuestas.csv")
        B = B[B.ev >= 0.03]
        out["valor"] = [{"mercado": k, "n": int(len(g)), "ganadas": int((g.won & ~g.push).sum()),
                         "perdidas": int((~g.won & ~g.push).sum()), "roi": round(float(g.profit.mean()), 4)}
                        for k, g in B.groupby("market")]
    return out


def logos():
    """Logos oficiales (URLs de nflverse) solo si config/pagina.json tiene "logos": true."""
    try:
        cfg = json.load(open("config/pagina.json"))
    except Exception:
        cfg = {}
    if os.environ.get("SIN_LOGOS") or not cfg.get("logos") or not os.path.exists("data/teams_logos.csv"):
        return None
    t = pd.read_csv("data/teams_logos.csv")
    col = cfg.get("logo_columna", "team_logo_espn")
    return {r.team_abbr: getattr(r, col) for r in t.itertuples() if isinstance(getattr(r, col), str)}


def semillas(game_ids):
    """Momios de props capturados de FanDuel (data/semillas/*.semilla.json), solo partidos actuales."""
    import glob
    out = []
    for f in sorted(glob.glob("data/semillas/*.semilla.json")):
        d = json.load(open(f, encoding="utf-8"))
        if d.get("game_id") in set(game_ids):
            out.append(d)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--semanas", type=int, default=2)
    ap.add_argument("--salida", default="web/modelo_nfl.html")
    ap.add_argument("--sin-momios", action="store_true", help="no descargar momios por casa (ahorra créditos)")
    ap.add_argument("--solo-lineas", action="store_true", help="solo ganador, spread y total (3 créditos): sin totales por equipo")
    a = ap.parse_args()

    games = load_games("data/games.csv")
    from nflmodel.data import avisa_qb
    for t in avisa_qb(games):
        print("REVISAR QB ·", t)
    long = get_long()
    train = long[(long.season >= 2007) & long.points.notna()]
    m = NFLModel(mode="modelo").fit(train, games[LINE_COLS])
    long = long.assign(pred=m.predict_points(long))

    pend = games[games.home_score.isna()].sort_values("gameday")
    weeks = pend[["season", "week"]].drop_duplicates().head(a.semanas)
    teams = team_info()
    nick = lambda t: teams.get(t, {}).get("apodo", t)
    t_now = int(weeks.iloc[0].season) * 30 + int(weeks.iloc[0].week)
    tt = team_table(long, t_now)
    # titular previo de cada equipo (para la nota de cambio de QB)
    ls = long.sort_values(["team", "t"])
    long["prev_qb"] = ls.groupby("team")["qb"].shift(1).reindex(long.index)
    partidos = []
    for s, w in weeks.itertuples(index=False):
        tgt = long[(long.season == s) & (long.week == w) & long.points.isna()]
        for gid, g in tgt.groupby("game_id"):
            h = g[g.side == "home"].iloc[0]
            v = g[g.side == "away"].iloc[0]
            gm = games[games.game_id == gid].iloc[0]
            datos = {}
            notas = []
            if gm.div_game == 1:
                notas.append("Partido divisional: se enfrentan dos veces por temporada y suelen ser más cerrados.")
            for side, row, orow in (("visita", v, h), ("local", h, v)):
                st = season_stats(games, row.team, s, gm.gameday)
                st["ult5"] = recent(games, row.team, gm.gameday, 5)
                st["ult_sede"] = recent(games, row.team, gm.gameday, 3, side)
                st["hist"] = recent(games, row.team, gm.gameday, 20)   # para el historial con filtros
                st["sit"] = sit_stats(games, row.team, s, gm.gameday)   # zona roja, 3a oportunidad, etc.
                tr = tt.loc[row.team] if row.team in tt.index else None
                st.update({
                    "descanso": clean(row.rest),
                    "qb": clean(row.qb), "qb_rating": clean(round(row.qb_rating, 3)) if pd.notna(row.get("qb_rating")) else None,
                    "qb_db": int(row.qb_db) if pd.notna(row.get("qb_db")) else None,
                    "qb_rank": int((tt.qb_rating > row.qb_rating).sum() + 1) if pd.notna(row.get("qb_rating")) else None,
                    "rk": {k: int(tr[f"rk_{k}"]) for k in ["of_epa", "de_epa", "of_pass", "de_pass", "of_rush", "de_rush", "net"]} if tr is not None else None,
                })
                datos[side] = st
                notas += notes_for(gm, side, row, orow, tt, nick, clean(row.prev_qb))
            for side in ("local", "visita"):
                st = datos[side]
                team = gid and (h.team if side == "local" else v.team)
                if st["n"] >= 5 and st["ov"] / st["n"] >= 0.7:
                    notas.append(f"{nick(team)} ha ido al over en {st['ov']} de {st['n']} partidos esta temporada.")
                if st["n"] >= 5 and st["ov"] / st["n"] <= 0.3:
                    notas.append(f"{nick(team)} ha ido al under en {st['n'] - st['ov']} de {st['n']} partidos esta temporada.")
                if st["n"] >= 5 and st["ats_w"] / st["n"] >= 0.7:
                    notas.append(f"{nick(team)} cubre el spread en {st['ats_w']} de {st['n']} partidos esta temporada.")
                if st["n"] >= 5 and st["ats_w"] / st["n"] <= 0.3:
                    notas.append(f"{nick(team)} solo ha cubierto en {st['ats_w']} de {st['n']} partidos esta temporada.")
            datos["h2h"] = h2h(games, h.team, v.team, gm.gameday)
            datos["clasif"] = clasif_for(games, s, gm.gameday, [v.team, h.team])
            partidos.append({
                "datos": datos, "notas": notas,
                "id": gid, "temporada": int(s), "semana": int(w),
                "fecha": gm.gameday.strftime("%Y-%m-%d"), "hora": clean(gm.gametime),
                "local": h.team, "visita": v.team, "neutral": bool(gm.location != "Home"),
                "div": bool(gm.div_game == 1),
                "qb_local": clean(gm.home_qb_name), "qb_visita": clean(gm.away_qb_name),
                "estadio": clean(gm.stadium), "techo": clean(gm.roof),
                "pts_local": round(float(h.pred), 2), "pts_visita": round(float(v.pred), 2),
                "lineas": {c: clean(gm[c]) for c in LINE_COLS[1:]},
            })
    # titulares lesionados del reporte final: ajustan la proyección propia (no las señales tempranas)
    from nflmodel.lesiones import ajusta
    print(f"Lesiones: {ajusta(partidos)} partidos con titulares fuera")
    # clima (Open-Meteo, gratis): solo se muestra y marca "Under por viento"; no cambia probabilidades
    cl = {}
    try:
        from nflmodel import clima
        cl = clima.pronosticos(games)
        n = 0
        for p in partidos:
            if cl.get(p["id"]):
                p["clima"] = cl[p["id"]]
                n += bool(p["clima"].get("alerta"))
        print(f"Clima: {sum(1 for p in partidos if p.get('clima'))} partidos con pronóstico · {n} alertas")
    except Exception as ex:
        print("No se pudo obtener el clima:", ex)
    # Polymarket (gratis): probabilidad de ganar y su movimiento; solo informativo
    try:
        from nflmodel import polymarket
        pm = polymarket.para_pagina(games, [p["id"] for p in partidos])
        for p in partidos:
            if pm.get(p["id"]):
                p["poly"] = pm[p["id"]]
        print(f"Polymarket: {len(pm)} de {len(partidos)} partidos")
    except Exception as ex:
        print("No se pudo obtener Polymarket:", ex)
    # ¿cuándo apostar? hasta el martes anterior al juego; no aplica si falta un partido antes o el QB está por confirmar
    from nflmodel.data import qb_por_confirmar
    from nflmodel.registro import datos_completos, es_preliminar, fin_temprana
    duda, pend = qb_por_confirmar(games), games[games.home_score.isna()]
    for p in partidos:
        g = games[games.game_id == p["id"]].iloc[0]
        p["cuando"] = {"hasta": fin_temprana(g).strftime("%Y-%m-%dT%H:%M:%SZ"), "qb": sorted({p["local"], p["visita"]} & duda),
                       "pre": bool(es_preliminar(pend, g) or not datos_completos(long, g))}
    # reparto de apuestas y dinero (capturado a mano); solo informativo
    from nflmodel import apuestas
    ad = apuestas.para_pagina([p["id"] for p in partidos], games=games)
    for p in partidos:
        if ad.get(p["id"]):
            p["reparto"] = ad[p["id"]]
    print(f"Apuestas y dinero: {len(ad)} de {len(partidos)} partidos")
    # momios por casa (The Odds API), si hay clave en config/odds_api.json
    from nflmodel import momios
    casas_info = None
    if not a.sin_momios:
        try:
            casas_info = momios.update(games, pd.Timestamp.now("UTC").strftime("%Y-%m-%dT%H:%MZ"))
            if casas_info:
                w0 = pend.merge(weeks.head(1), on=["season", "week"])
                tti = None if a.solo_lineas else momios.update_team_totals(games, list(w0.game_id))
                if tti:
                    print(f"Totales por equipo FanDuel: {tti.get('partidos')} partidos · créditos restantes {tti.get('restantes')}")
                print(f"Momios por casa: {casas_info.get('partidos')} partidos · créditos restantes {casas_info.get('restantes')}")
        except Exception as ex:
            print("No se pudieron descargar momios por casa:", ex)

    # historial de líneas: foto de las líneas actuales (solo si cambiaron) + cierres
    from nflmodel.lineas import COLS as LCOLS, add_closings, for_page, snapshot
    snap = pend[pend.spread_line.notna() | pend.total_line.notna()]
    snapshot(snap[["game_id"] + LCOLS])
    add_closings(games)

    props = calib = mets = None
    if os.path.exists("data/jugadores.csv"):
        from nflmodel.props import load_trimmed, run_props
        print("Proyectando props de jugadores (≈1 min)...")
        pw = load_trimmed("data/jugadores.csv")
        inj = pd.read_csv("data/lesiones.csv") if os.path.exists("data/lesiones.csv") else None
        upg = pend.merge(weeks, on=["season", "week"])
        ex = pd.read_csv("data/jugadores_extra.csv") if os.path.exists("data/jugadores_extra.csv") else None
        pr = pd.read_csv("data/equipo_proe.csv") if os.path.exists("data/equipo_proe.csv") else None
        props, calib, mets = run_props(pw, games, upg, inj, ex, pr, clima=cl)
        from nflmodel.props import apply_rol_nuevo, drop_moved
        props, quitados = drop_moved(props)
        if quitados:
            print("Jugadores en otro equipo (quitados):", quitados)
        props = apply_rol_nuevo(props)
    data = {
        "generado": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M"),
        "n_entrenamiento": m.n_train_,
        "dist": {"margen_mkt": dist_json(m.margin_mkt_), "total_mkt": dist_json(m.total_mkt_),
                 "equipo_mkt": dist_json(m.team_mkt_), "margen": dist_json(m.margin_),
                 "total": dist_json(m.total_), "equipo": dist_json(m.team_)},
        "equipos": teams,
        "partidos": partidos,
        "ranking": ratings(tt, teams, games, int(weeks.iloc[0].season), pd.Timestamp("2100-01-01")),
        "backtest": backtest_summary(),
        "props": props, "props_calib": calib, "props_met": mets,
        "registro": [],
        "casas": momios.for_page([p["id"] for p in partidos]),
        "casas_nombres": momios.NOMBRES,
        "casas_hist": momios.historial([p["id"] for p in partidos], games),
        "analisis": analisis_historico(),
        "lineas": for_page([p["id"] for p in partidos]),
        "ediciones_semilla": semillas([p["id"] for p in partidos]),
        "logos": logos(),
    }
    # registro: se guarda EXACTAMENTE lo que esta página va a mostrar (mismos datos, mismo cálculo)
    from nflmodel.pagina import picks_de_pagina
    from nflmodel.registro import update as reg_update
    data["registro"] = reg_update(games, long, picks_de_pagina(data), int(weeks.iloc[0].season), LINE_COLS)
    data["registro_dinero"] = apuestas.registro(games)
    data["patrones"] = apuestas.PATRONES
    # señales por underdog (gratis: usa resultados y las líneas ya guardadas)
    from nflmodel import underdogs
    underdogs.actualiza(games, data)
    data["registro_underdogs"] = underdogs.registro(games)
    # aviso de cada partido: patrones de dinero y boletos + señales del underdog
    apuestas.avisos_pagina(games, partidos)
    data["registro_avisos"] = [{**x, "prueba": False} for x in json.load(open("data/avisos_antes.json"))] + \
        [x for x in apuestas.registro_avisos(games, json.load(open(underdogs.PATH))) if x["prueba"]]
    data["underdogs"] = {"senales": underdogs.SENALES, "evitar": underdogs.EVITAR, "antes": underdogs.ANTES}
    from nflmodel.registro_props import para_pagina as reg_props
    from nflmodel.props import load_trimmed
    data["registro_props"] = reg_props(games, load_trimmed("data/jugadores.csv"), pd.read_csv("data/jugadores_extra.csv")) if os.path.exists("data/jugadores.csv") else []
    print("Registro de props:", {r["id"]: sum("real" in p for p in r["props"]) for r in data["registro_props"]})
    tpl = open(os.path.join(os.path.dirname(__file__) or ".", "web", "plantilla.html"), encoding="utf-8").read()
    html = tpl.replace("/*__DATOS__*/null", json.dumps(data, ensure_ascii=False, separators=(",", ":")))
    os.makedirs(os.path.dirname(a.salida), exist_ok=True)
    open(a.salida, "w", encoding="utf-8").write(html)
    print(f"Página generada: {a.salida} ({len(partidos)} partidos, {len(html)/1024:.0f} KB)")


if __name__ == "__main__":
    main()
