"""Titulares lesionados (sin contar QB) según el reporte final de la semana.

Cada titular fuera le quita `PESO` puntos a su equipo en la proyección propia. "Titular" = jugó en promedio al menos
40% de las jugadas en sus últimos 6 partidos; cuenta según ese % y ×0.8 si está como Doubtful.
Prueba 26-dic-2026 (claude/modelo-nfl-prueba-margen-y-ganador.md): error del margen 9.880 -> 9.851 en 2016-2026,
mejora en 10 de 11 temporadas. No cambia el total ni se usa en las señales tempranas.
"""
from __future__ import annotations

import json
import os

import pandas as pd

from .data import norm_team

PESO, MIN_USO, DUDOSO = 0.64, 0.40, 0.80
PATH = "data/uso_titulares.csv"
GRUPO = {**dict.fromkeys(["T", "G", "C", "OL", "OT", "OG"], "OL"), **dict.fromkeys(["WR", "TE"], "REC"),
         **dict.fromkeys(["RB", "FB", "HB"], "RB"),
         **dict.fromkeys(["DE", "DT", "NT", "DL", "LB", "OLB", "ILB", "MLB", "EDGE"], "FRENTE"),
         **dict.fromkeys(["CB", "S", "SS", "FS", "DB"], "DB")}


def guarda_uso(archivos: list, players_csv: str = "data/players.csv", path: str = PATH) -> pd.DataFrame:
    """Últimas 6 apariciones de cada jugador (snap counts de nflverse), sumadas a lo ya guardado."""
    S = pd.concat([pd.read_csv(f) for f in archivos if os.path.exists(f)], ignore_index=True)
    ids = pd.read_csv(players_csv, low_memory=False).dropna(subset=["pfr_id"]).drop_duplicates("pfr_id").set_index("pfr_id").gsis_id
    S = pd.DataFrame({"gsis_id": S.pfr_player_id.map(ids), "t": S.season * 30 + S.week, "grupo": S.position.map(GRUPO),
                      "pct": S[["offense_pct", "defense_pct"]].max(axis=1)}).dropna()
    S = S[S.pct > 0]
    if os.path.exists(path):
        S = pd.concat([pd.read_csv(path), S], ignore_index=True)
    S = S.drop_duplicates(["gsis_id", "t"], keep="last").sort_values(["gsis_id", "t"]).groupby("gsis_id").tail(6)
    S.to_csv(path, index=False)
    return S


def bajas_manuales(season: int, week: int, path: str = "config/bajas_manual.json", players: str = "data/players.csv") -> pd.DataFrame:
    """Jugadores de config/bajas_manual.json como 'Out', con su equipo y posición."""
    c = ["season", "week", "gsis_id", "full_name", "report_status", "team", "position"]
    L = json.load(open(path)).get(f"{season}_{week}", []) if os.path.exists(path) else []
    if not L:
        return pd.DataFrame(columns=c)
    P = pd.read_csv(players, low_memory=False).drop_duplicates("gsis_id").set_index("gsis_id")
    return pd.DataFrame([[season, week, i, n, "Out", P.latest_team.get(i), P.position.get(i)] for i, n in L], columns=c)


def titulares_fuera(season: int, week: int, lesiones: str = "data/lesiones.csv", path: str = PATH) -> dict:
    """{equipo: {"n": titulares fuera (ponderados), "pts": puntos que resta, "quien": [[nombre, posición, estado], ...]}}"""
    if not (os.path.exists(lesiones) and os.path.exists(path)):
        return {}
    I = pd.read_csv(lesiones, low_memory=False)
    M = bajas_manuales(season, week)      # inactivos de última hora: mandan sobre el reporte del viernes
    I = pd.concat([I[~((I.season == season) & (I.week == week) & I.gsis_id.isin(M.gsis_id))], M], ignore_index=True)
    I = I[(I.season == season) & (I.week == week) & I.report_status.isin(["Out", "Doubtful"]) & (I.position != "QB")]
    I = I.assign(team=norm_team(I.team)).drop_duplicates(["team", "gsis_id"])
    U, t = pd.read_csv(path), season * 30 + week
    U = U[(U.t < t) & (U.t >= t - 40)].groupby("gsis_id").pct.mean()
    out = {}
    for r in I.itertuples():
        u = U.get(r.gsis_id)
        if u is None or u < MIN_USO:
            continue
        d = out.setdefault(r.team, {"n": 0.0, "quien": []})
        d["n"] += u * (1 if r.report_status == "Out" else DUDOSO)
        d["quien"].append([u, r.full_name, r.position, r.report_status])
    return {k: {"n": round(float(d["n"]), 2), "pts": round(PESO * float(d["n"]), 2), "quien": [q[1:] for q in sorted(d["quien"], reverse=True)]}
            for k, d in out.items()}


def ajusta(partidos: list) -> int:
    """Aplica el ajuste a pts_local/pts_visita (mitad a cada lado: el total no cambia). `aj` = puntos sumados al margen del local."""
    memo, k = {}, 0
    for p in partidos:
        key = (p["temporada"], p["semana"])
        F = memo.setdefault(key, titulares_fuera(*key))
        L, V = F.get(p["local"]), F.get(p["visita"])
        if not L and not V:
            continue
        aj = round((V["pts"] if V else 0) - (L["pts"] if L else 0), 2)
        p["pts_local"], p["pts_visita"] = round(p["pts_local"] + aj / 2, 2), round(p["pts_visita"] - aj / 2, 2)
        p["aj"], p["bajas"] = aj, {"local": L, "visita": V}
        k += 1
    return k
