"""Genera web/jugadores_<temporada>.json: el partido a partido de QB, RB, WR y TE de una temporada ya
terminada, para el filtro "Temporada pasada" del Analizador de props (no usa The Odds API).

Esa temporada no cambia, así que el archivo se genera una vez y se guarda en el repositorio.
Cada fila trae su contexto porque el jugador pudo cambiar de equipo:
  [sem, equipo, rival, local(1/0), pts_equipo, pts_rival, linea_equipo, total, divisional(1/0), ...columnas, snap%]

Uso: python generar_previa.py --raw ../raw_players --temporada 2025
"""
import argparse
import json
import os

import pandas as pd

from generar_equipos import GRUPOS, FUENTE, DEC, grupo, num, norm
from nflmodel.data import load_games


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="../raw_players")
    ap.add_argument("--temporada", type=int, default=2025)
    ap.add_argument("--salida")
    a = ap.parse_args()
    salida = a.salida or f"web/jugadores_{a.temporada}.json"
    yr = a.temporada

    ps = pd.read_csv(os.path.join(a.raw, f"stats_player_week_{yr}.csv"), low_memory=False)
    ps = ps[ps.season_type == "REG"].copy()
    sn = pd.read_csv(os.path.join(a.raw, f"snap_counts_{yr}.csv"))
    games = load_games("data/games.csv")
    g = games[(games.season == yr) & (games.game_type == "REG")] if "game_type" in games else games[games.season == yr]

    ctx = {}
    for r in g.itertuples():
        for tm, op, casa, pf, pa in ((r.home_team, r.away_team, 1, r.home_score, r.away_score), (r.away_team, r.home_team, 0, r.away_score, r.home_score)):
            ln = None if pd.isna(r.spread_line) else float(-r.spread_line if casa else r.spread_line)
            ctx[(tm, int(r.week))] = [op, casa, num(pf), num(pa), ln, None if pd.isna(r.total_line) else float(r.total_line), int(r.div_game == 1)]

    snp = {}
    sn["nm"] = sn.player.map(norm)
    for r in sn.itertuples():
        snp[(r.team, r.week, r.nm)] = round(100 * float(r.offense_pct or 0))

    ps["g"] = [grupo(p, q) for p, q in zip(ps.position, ps.position_group)]
    ps = ps[ps.g.isin(["QB", "RB", "WR"])].copy()
    ps["fl"] = ps[["rushing_fumbles_lost", "receiving_fumbles_lost", "sack_fumbles_lost"]].fillna(0).sum(axis=1)
    ps["nm"] = ps.player_display_name.map(norm)

    out = {}
    for pid, d in ps.sort_values("week").groupby("player_id"):
        gq = d.g.iloc[-1]
        cols = GRUPOS[gq]
        log = []
        for _, r in d.iterrows():
            c = ctx.get((r.team, int(r.week)))
            if not c:
                continue
            src = lambda k: "receiving_air_yards" if (k == "air" and gq != "QB") else FUENTE.get(k, k)
            vals = [num(r[src(k)], DEC.get(k, 0)) if src(k) in r else None for k in cols]
            log.append([int(r.week), r.team] + c + vals + [snp.get((r.team, int(r.week), r.nm))])
        if not log:
            continue
        u = d.iloc[-1]
        out[pid] = {"n": u.player_display_name, "pos": u.position, "g": gq, "log": log}

    res = {"temporada": yr, "cols": {k: GRUPOS[k] for k in ("QB", "RB", "WR")},
           "ctx": ["sem", "equipo", "rival", "local", "pf", "pa", "linea", "total", "div"], "jugadores": out}
    with open(salida, "w", encoding="utf-8") as fh:
        json.dump(res, fh, ensure_ascii=False, separators=(",", ":"))
    print(f"Temporada {yr}: {salida} ({len(out)} jugadores, {os.path.getsize(salida) // 1024} KB)")


if __name__ == "__main__":
    main()
