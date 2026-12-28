"""Señales por underdog (spread). Cuenta cuántas de cinco reglas cumple el underdog de cada partido.

Medido en 5,665 partidos de 2006 a 2026 (la del modelo, desde 2012) contra la línea de cierre, 28-dic-2026. Con dos o
más señales cubrió 54.5% (52.9% hasta 2016 y 56.2% después). Se probaron unas 35 ideas: la prueba limpia empieza en la semana 17
de 2026. NO cambiar las reglas. Se guarda lo último que mostró la página antes de cada partido (data/underdogs.json).
"""
import json
import os

import numpy as np
import pandas as pd

PATH = "data/underdogs.json"
SENALES = {"frio": "No cubrió sus últimos 3 partidos",
           "div": "Visitante en partido divisional",
           "modelo": "El modelo lo ve 2+ puntos mejor que la línea",
           "paliza": "Viene de perder por 17 o más",
           "total": "Total de 41 o menos"}
EVITAR = "Local con igual o mejor récord que el favorito"
# récord por señal y por número de señales: [ganó, perdió, push]
ANTES = {"frio": [321, 258, 15], "div": [665, 575, 29], "modelo": [521, 453, 17], "paliza": [485, 436, 16], "total": [713, 651, 46],
         "evitar": [133, 162, 6], "n0": [999, 1057, 54], "n1": [1129, 1047, 64], "n2": [703, 586, 26]}
PRUEBA_DESDE = (2026, 17)


def _previos(games: pd.DataFrame) -> pd.DataFrame:
    """Partidos ya jugados, una fila por equipo: margen, si cubrió (+1/0/-1) y si ganó."""
    h = games[games.home_score.notna()]
    m = h.home_score - h.away_score
    L = pd.concat([pd.DataFrame({"season": h.season, "week": h.week, "t": h.home_team, "m": m, "c": np.sign(m - h.spread_line)}),
                   pd.DataFrame({"season": h.season, "week": h.week, "t": h.away_team, "m": -m, "c": np.sign(h.spread_line - m)})])
    L["w"] = (L.m > 0) + 0.5 * (L.m == 0)
    return L.sort_values(["t", "season", "week"])


def senales(g, linea: float, total: float, margen: float | None, prev: dict) -> dict | None:
    """g: partido; linea > 0 = local favorito; margen: proyección del local sin lesiones; prev: {equipo: filas de la temporada}."""
    if not linea or linea != linea:
        return None
    local = linea < 0
    dog, fav = (g.home_team, g.away_team) if local else (g.away_team, g.home_team)
    vacio = pd.DataFrame(columns=["week", "m", "c", "w"])
    d, f = (prev.get((g.season, t), vacio) for t in (dog, fav))
    d, f = d[d.week < g.week], f[f.week < g.week]
    s = []
    if len(d) >= 3 and d.c.tail(3).sum() <= -3:
        s.append("frio")
    if g.div_game == 1 and not local:
        s.append("div")
    if margen is not None and margen == margen and abs(linea) + (margen if local else -margen) >= 2:
        s.append("modelo")
    if len(d) and d.m.iloc[-1] <= -17:
        s.append("paliza")
    if total == total and total is not None and total <= 41:
        s.append("total")
    return {"dog": dog, "fav": fav, "linea": float(abs(linea)), "s": s,
            "evitar": bool(local and len(d) >= 4 and len(f) and d.w.mean() >= f.w.mean())}


def _grupos(games):
    return {k: v for k, v in _previos(games).groupby(["season", "t"])}


def actualiza(games: pd.DataFrame, data: dict, path: str = PATH) -> None:
    """Calcula las señales con las líneas que muestra la página y congela cada partido al empezar."""
    from .pagina import Pagina
    from .registro import _inicio
    P, G, prev = Pagina(data), games.set_index("game_id", drop=False), _grupos(games)
    reg, ahora = (json.load(open(path)) if os.path.exists(path) else {}), pd.Timestamp.now("UTC")
    for p in data["partidos"]:
        g = G.loc[p["id"]]
        if ahora >= _inicio(g):
            if p["id"] in reg:
                p["dog"] = reg[p["id"]]
            continue
        L = P.lineas(p, P.casa)
        x = senales(g, L.get("spread_line"), L.get("total_line"), p["pts_local"] - p["pts_visita"] - (p.get("aj") or 0), prev)
        if x is None:
            continue
        if (p.get("cuando") or {}).get("qb"):      # QB por confirmar: la proyección no sirve y esa señal no cuenta
            x["s"] = [s for s in x["s"] if s != "modelo"]
        o = L.get("home_spread_odds" if x["dog"] == p["local"] else "away_spread_odds")
        x["momio"] = float(o) if o is not None and o == o else -110.0
        x["ts"] = ahora.strftime("%Y-%m-%dT%H:%MZ")
        reg[p["id"]] = p["dog"] = x
    json.dump(reg, open(path, "w"), ensure_ascii=False, indent=0)


def registro(games: pd.DataFrame, path: str = PATH) -> list:
    """Partidos terminados desde la semana 17: cómo le fue al underdog contra la línea guardada."""
    G, out = games.set_index("game_id"), []
    for gid, x in (json.load(open(path)) if os.path.exists(path) else {}).items():
        if gid not in G.index or pd.isna(G.loc[gid].home_score) or (int(G.loc[gid].season), int(G.loc[gid].week)) < PRUEBA_DESDE:
            continue
        g = G.loc[gid]
        m = (g.home_score - g.away_score) * (1 if x["dog"] == g.home_team else -1) + x["linea"]
        o = x["momio"]
        out.append({**x, "id": gid, "sem": int(g.week), "local": g.home_team, "visita": g.away_team, "pl": int(g.home_score), "pv": int(g.away_score),
                    "ok": None if m == 0 else bool(m > 0), "gan": 0 if m == 0 else -1 if m < 0 else round(100 / -o if o < 0 else o / 100, 4)})
    return out
