"""Genera web/equipos.json para la pestaña "Equipos" de la página (no usa The Odds API).

Fuentes (nflverse): estadísticas por jugador y partido, snaps, reporte de lesiones, calendario/resultados
(data/games.csv) y datos situacionales por equipo-partido (data/team_sit.csv).

Uso: python generar_equipos.py [--raw ../raw_players] [--salida web/equipos.json] [--temporada 2026]
"""
import argparse
import json
import os
import re

import numpy as np
import pandas as pd

from generar_pagina import standings
from nflmodel.data import load_games

# columnas del partido a partido de cada grupo: (clave, columna de nflverse o fórmula)
GRUPOS = {
    "QB": ["cmp", "att", "pyds", "ptd", "int", "sk", "pepa", "cpoe", "air", "p1d", "car", "ryds", "rtd", "fl"],
    "RB": ["car", "ryds", "rtd", "r1d", "repa", "tgt", "rec", "yds", "td", "yac", "fl"],
    "WR": ["tgt", "rec", "yds", "td", "air", "yac", "c1d", "cepa", "tsh", "car", "ryds", "fl"],
    "DEF": ["tkl", "solo", "tfl", "sk", "qbh", "int", "pd", "ff", "fr", "dtd"],
    "K": ["fgm", "fga", "lng", "fg39", "fg39a", "fg49", "fg49a", "fg50", "fg50a", "xpm", "xpa"],
    "P": ["pun", "pyd", "net", "in20", "plng", "tb"],
}
FUENTE = {
    "cmp": "completions", "att": "attempts", "pyds": "passing_yards", "ptd": "passing_tds", "int": "passing_interceptions",
    "sk": "sacks_suffered", "pepa": "passing_epa", "cpoe": "passing_cpoe", "air": "passing_air_yards", "p1d": "passing_first_downs",
    "car": "carries", "ryds": "rushing_yards", "rtd": "rushing_tds", "r1d": "rushing_first_downs", "repa": "rushing_epa",
    "tgt": "targets", "rec": "receptions", "yds": "receiving_yards", "td": "receiving_tds", "yac": "receiving_yards_after_catch",
    "c1d": "receiving_first_downs", "cepa": "receiving_epa", "tsh": "target_share",
    "solo": "def_tackles_solo", "tfl": "def_tackles_for_loss", "qbh": "def_qb_hits", "pd": "def_pass_defended",
    "ff": "def_fumbles_forced", "fr": "fumble_recovery_opp", "dtd": "def_tds",
    "fgm": "fg_made", "fga": "fg_att", "lng": "fg_long", "xpm": "pat_made", "xpa": "pat_att",
    "pun": "pt_att", "pyd": "pt_yards", "net": "pt_net_yards", "in20": "pt_inside_20", "plng": "pt_long", "tb": "pt_touchback",
}
DEC = {"pepa": 1, "cpoe": 1, "repa": 1, "cepa": 1, "tsh": 3}
norm = lambda s: re.sub(r"[^a-z]", "", re.sub(r"\b(jr|sr|ii|iii|iv|v)\b\.?", "", str(s).lower()))


def grupo(pos, pg):
    if pos == "QB": return "QB"
    if pos in ("RB", "FB", "HB"): return "RB"
    if pos in ("WR", "TE"): return "WR"
    if pos == "K": return "K"
    if pos == "P": return "P"
    if pg in ("DL", "LB", "DB"): return "DEF"
    return None


def num(x, d=0):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return None
    return round(float(x), d) if d else int(round(float(x)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="../raw_players")
    ap.add_argument("--salida", default="web/equipos.json")
    ap.add_argument("--temporada", type=int)
    a = ap.parse_args()

    games = load_games("data/games.csv")
    season = a.temporada or int(games[games.home_score.notna()].season.max())
    f = lambda n: next((os.path.join(a.raw, x) for x in (n, n + ".gz") if os.path.exists(os.path.join(a.raw, x))), None)
    ps = pd.read_csv(f(f"stats_player_week_{season}.csv"), low_memory=False)
    ps = ps[ps.season_type == "REG"] if "season_type" in ps else ps
    sn = pd.read_csv(f(f"snap_counts_{season}.csv")) if f(f"snap_counts_{season}.csv") else pd.DataFrame()
    inj = pd.read_csv(f(f"injuries_{season}.csv")) if f(f"injuries_{season}.csv") else pd.DataFrame()
    tl = pd.read_csv("data/teams_logos.csv").set_index("team_abbr")

    sg = games[(games.season == season)].sort_values("gameday")
    jug = sg[sg.home_score.notna()]
    teams = sorted(set(sg.home_team) | set(sg.away_team))

    # ---------------- jugadores ----------------
    ps = ps.copy()
    ps["g"] = [grupo(p, q) for p, q in zip(ps.position, ps.position_group)]
    ps = ps[ps.g.notna()].copy()
    ps["fl"] = ps[["rushing_fumbles_lost", "receiving_fumbles_lost", "sack_fumbles_lost"]].fillna(0).sum(axis=1)
    ps["tkl"] = ps[["def_tackles_solo", "def_tackle_assists"]].fillna(0).sum(axis=1)
    ps["sk_def"] = ps["def_sacks"]
    ps["fg39"] = ps[["fg_made_0_19", "fg_made_20_29", "fg_made_30_39"]].fillna(0).sum(axis=1)
    ps["fg39a"] = ps["fg39"] + ps[["fg_missed_0_19", "fg_missed_20_29", "fg_missed_30_39"]].fillna(0).sum(axis=1)
    ps["fg49"] = ps["fg_made_40_49"].fillna(0); ps["fg49a"] = ps["fg49"] + ps["fg_missed_40_49"].fillna(0)
    ps["fg50"] = ps[["fg_made_50_59", "fg_made_60_"]].fillna(0).sum(axis=1)
    ps["fg50a"] = ps["fg50"] + ps[["fg_missed_50_59", "fg_missed_60_"]].fillna(0).sum(axis=1)
    # snaps: % de su unidad en cada partido
    snp = {}
    if not sn.empty:
        sn["nm"] = sn.player.map(norm)
        for r in sn.itertuples():
            v = max(r.offense_pct or 0, r.defense_pct or 0)
            if r.position in ("K", "P"): v = r.st_pct or 0
            snp[(r.team, r.week, r.nm)] = round(100 * float(v))
    ps["nm"] = ps.player_display_name.map(norm)

    def valor(r, k, g):
        if k == "sk" and g == "DEF":
            return num(r["sk_def"], 1)
        col = "receiving_air_yards" if (k == "air" and g in ("WR", "RB")) else FUENTE.get(k, k)
        v = r[col] if col in r else None
        return num(v, DEC.get(k, 0)) if k not in ("sk",) else num(v)

    jugadores = {t: {g: [] for g in GRUPOS} for t in teams}
    for (pid, team), d in ps.sort_values("week").groupby(["player_id", "team"]):
        g = d.g.iloc[-1]
        cols = GRUPOS[g]
        log = []
        for _, r in d.iterrows():
            fila = [int(r.week), r.opponent_team] + [valor(r, k, g) for k in cols] + [snp.get((team, int(r.week), r.nm))]
            log.append(fila)
        # descartar jugadores sin participación en su grupo
        idx = {k: i + 2 for i, k in enumerate(cols)}
        act = {"QB": ["att", "car"], "RB": ["car", "tgt"], "WR": ["tgt", "car"], "DEF": ["tkl", "sk", "pd", "int"],
               "K": ["fga", "xpa"], "P": ["pun"]}[g]
        if not any((x[idx[k]] or 0) > 0 for x in log for k in act):
            continue
        u = d.iloc[-1]
        jugadores[team][g].append({"id": pid, "n": u.player_display_name, "pos": u.position, "log": log})

    # ---------------- estadísticas de equipo (ataque y lo que permite la defensa) ----------------
    tg = ps.groupby(["team", "game_id"]).agg(
        pyds=("passing_yards", "sum"), skyd=("sack_yards_lost", "sum"), ryds=("rushing_yards", "sum"),
        att=("attempts", "sum"), car=("carries", "sum"), sk=("sacks_suffered", "sum"), pen=("penalties", "sum"),
        peny=("penalty_yards", "sum"), int_=("passing_interceptions", "sum"), ptd=("passing_tds", "sum"), rtd=("rushing_tds", "sum")).reset_index()
    sit = pd.read_csv("data/team_sit.csv") if os.path.exists("data/team_sit.csv") else pd.DataFrame()
    filas = []
    for r in jug.itertuples():
        for tm, op, pf, pa in ((r.home_team, r.away_team, r.home_score, r.away_score), (r.away_team, r.home_team, r.away_score, r.home_score)):
            filas.append(dict(team=tm, opp=op, game_id=r.game_id, pf=pf, pa=pa))
    G = pd.DataFrame(filas).merge(tg, on=["team", "game_id"], how="left")
    if not sit.empty:
        G = G.merge(sit[["game_id", "team", "jugadas", "yardas", "primeros", "ter_int", "ter_conv", "zr_series", "zr_td", "perdidas"]], on=["game_id", "team"], how="left")
    G = G.fillna(0)
    G["netp"] = G.pyds - G.skyd
    of = G.groupby("team").sum(numeric_only=True)
    de = G.groupby("opp").sum(numeric_only=True)
    n = G.groupby("team").size()

    def mets(S, nn):
        return pd.DataFrame({
            "pts": S.pf / nn, "yds": (S.netp + S.ryds) / nn, "pyds": S.netp / nn, "ryds": S.ryds / nn,
            "ypj": S.yardas / S.jugadas.replace(0, np.nan), "ypc": S.ryds / S.car.replace(0, np.nan),
            "ypa": S.netp / (S.att + S.sk).replace(0, np.nan), "pd1": S.primeros / nn,
            "ter": S.ter_conv / S.ter_int.replace(0, np.nan), "zr": S.zr_td / S.zr_series.replace(0, np.nan),
            "sk": S.sk / nn, "to": S.perdidas / nn, "td": (S.ptd + S.rtd) / nn,
            "pase": (S.att + S.sk) / (S.att + S.sk + S.car).replace(0, np.nan), "pen": S.pen / nn, "peny": S.peny / nn})
    OF = mets(of, n)
    DE = mets(de.rename(columns={"pf": "pf"}), n)
    # en la defensa "pts" son los permitidos: el rival anotó pf desde su punto de vista
    DE["pts"] = de.pf / n
    DE = DE.drop(columns=["pen", "peny", "pase"])   # penalidades: solo del equipo completo; % de pase: solo ataque
    mayor_of = {"pts", "yds", "pyds", "ryds", "ypj", "ypc", "ypa", "pd1", "ter", "zr", "td"}
    neutras = {"pase"}

    def rk(df, lado):
        out = {}
        for c in df.columns:
            if c in neutras:
                asc = None
            elif lado == "of":
                asc = c not in mayor_of        # sacks recibidos, balones perdidos y penalidades: menos es mejor
            else:
                asc = c in mayor_of or c in ("pen", "peny")   # en defensa: permitir menos es mejor; sacks y balones logrados, más
            out[c] = df[c].rank(ascending=asc, method="min") if asc is not None else None
        return out
    rko, rkd = rk(OF, "of"), rk(DE, "de")

    # ---------------- clasificación y calendario ----------------
    ahora = pd.Timestamp.now()
    std = standings(games, season, ahora) or {}
    equipos = {}
    for t in teams:
        mine = sg[(sg.home_team == t) | (sg.away_team == t)]
        partidos = []
        for r in mine.itertuples():
            casa = r.home_team == t
            rival = r.away_team if casa else r.home_team
            p = {"sem": int(r.week), "fecha": pd.Timestamp(r.gameday).strftime("%Y-%m-%d"), "hora": r.gametime if isinstance(r.gametime, str) else None,
                 "rival": rival, "casa": bool(casa), "div": bool(r.div_game == 1)}
            if pd.notna(r.spread_line):
                p["linea"] = float(-r.spread_line if casa else r.spread_line)   # desde el equipo: negativo = favorito
            if pd.notna(r.total_line):
                p["total"] = float(r.total_line)
            if pd.notna(r.home_score):
                pf, pa = (r.home_score, r.away_score) if casa else (r.away_score, r.home_score)
                p.update(pf=int(pf), pa=int(pa))
                gm = G[(G.game_id == r.game_id) & (G.team == t)]
                go = G[(G.game_id == r.game_id) & (G.team == rival)]
                if len(gm):
                    p["ydf"] = int(gm.netp.iloc[0] + gm.ryds.iloc[0]); p["to"] = int(gm.perdidas.iloc[0]) if "perdidas" in gm else None
                if len(go):
                    p["yda"] = int(go.netp.iloc[0] + go.ryds.iloc[0]); p["tk"] = int(go.perdidas.iloc[0]) if "perdidas" in go else None
            partidos.append(p)
        les = []
        if not inj.empty:
            I = inj[(inj.team == t) & (inj.week == inj[inj.team == t].week.max())] if (inj.team == t).any() else inj.iloc[0:0]
            for r in I.itertuples():
                if not isinstance(r.report_status, str) and not isinstance(r.practice_status, str):
                    continue
                les.append({"n": r.full_name, "pos": r.position, "est": r.report_status if isinstance(r.report_status, str) else None,
                            "les": r.report_primary_injury if isinstance(r.report_primary_injury, str) else (r.practice_primary_injury if isinstance(r.practice_primary_injury, str) else None),
                            "prac": r.practice_status if isinstance(r.practice_status, str) else None, "sem": int(r.week)})
        orden = {"Out": 0, "Doubtful": 1, "Questionable": 2}
        les.sort(key=lambda x: (orden.get(x["est"], 3), x["pos"] or ""))
        ult = mine[mine.home_score.notna()]
        coach = None
        if len(ult):
            u = ult.iloc[-1]; coach = u.home_coach if u.home_team == t else u.away_coach
        st = std.get(t, {})
        stats = {}
        for lado, D, R in (("of", OF, rko), ("de", DE, rkd)):
            if t in D.index:
                stats[lado] = {c: [None if pd.isna(D.loc[t, c]) else round(float(D.loc[t, c]), 3),
                                   None if R[c] is None or pd.isna(R[c].loc[t]) else int(R[c].loc[t])] for c in D.columns}
        equipos[t] = {
            "nombre": tl.loc[t, "team_name"] if t in tl.index else t, "div": tl.loc[t, "team_division"] if t in tl.index else "",
            "coach": coach, "clasif": {k: st.get(k) for k in ("w", "l", "t", "pf", "pa", "dw", "dl", "dt", "racha", "seed", "pct")} if st else None,
            "partidos": partidos, "stats": stats, "lesiones": les, "jugadores": jugadores[t]}
    # lugar en la división
    for d in {e["div"] for e in equipos.values()}:
        M = sorted([t for t in teams if equipos[t]["div"] == d and equipos[t]["clasif"]],
                   key=lambda t: (-equipos[t]["clasif"]["pct"], -(equipos[t]["clasif"]["pf"] - equipos[t]["clasif"]["pa"])))
        for i, t in enumerate(M, 1):
            equipos[t]["clasif"]["divpos"] = i

    out = {"temporada": season, "generado": pd.Timestamp.now("UTC").strftime("%Y-%m-%d %H:%M UTC"),
           "semana_datos": int(ps.week.max()), "cols": GRUPOS, "equipos": equipos}
    os.makedirs(os.path.dirname(a.salida) or ".", exist_ok=True)
    with open(a.salida, "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, separators=(",", ":"))
    nj = sum(len(v) for e in equipos.values() for v in e["jugadores"].values())
    print(f"Equipos: {a.salida} ({len(equipos)} equipos, {nj} jugadores, {os.path.getsize(a.salida) // 1024} KB)")


if __name__ == "__main__":
    main()
