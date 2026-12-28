"""Registro de props: lo que el modelo proyectó antes del partido contra la línea de FanDuel, y lo que pasó.

Sale de data/props_lineas.csv, que se congela al empezar cada partido (bajar_props.py --recalcula). De cada línea se
toma el lado con mejor valor según el modelo. Anotador de TD va aparte: solo hay momio para "sí".
Resultados: nflverse y, mientras no publica el partido, el box score de ESPN.
"""
import json
import os
import re
import urllib.request

import pandas as pd

norm = lambda s: re.sub(r"[^a-z]", "", re.sub(r"\b(jr|sr|ii|iii|iv)\b\.?", "", s.lower()))
paga = lambda o: 100 / -o if o < 0 else o / 100
STATS = ["passing_yards", "passing_tds", "rushing_yards", "receiving_yards", "receptions"]


def _espn(event) -> dict:
    """{jugador: {stat: valor}} del box score. Vacío si el partido no ha terminado o no se pudo consultar."""
    try:
        u = f"https://site.api.espn.com/apis/site/v2/sports/football/nfl/summary?event={int(event)}"
        J = json.load(urllib.request.urlopen(u, timeout=20))
        if not J["header"]["competitions"][0]["status"]["type"]["completed"]:
            return {}
        C = {"passing": {"passingYards": "passing_yards", "passingTouchdowns": "passing_tds"},
             "rushing": {"rushingYards": "rushing_yards", "rushingTouchdowns": "td"},
             "receiving": {"receivingYards": "receiving_yards", "receptions": "receptions", "receivingTouchdowns": "td"}}
        out = {}
        for t in J["boxscore"]["players"]:
            for s in t["statistics"]:
                for a in s["athletes"]:
                    q = out.setdefault(norm(a["athlete"]["displayName"]), {})
                    for k, v in zip(s["keys"], a["stats"]):
                        c = C.get(s["name"], {}).get(k)
                        if c:
                            q[c] = q.get(c, 0) + float(v or 0)
        return out
    except Exception as e:  # sin conexión: queda pendiente
        print("ESPN no disponible:", e)
        return {}


def para_pagina(games: pd.DataFrame, pw: pd.DataFrame, ex: pd.DataFrame | None, path: str = "data/props_lineas.csv") -> list:
    if not os.path.exists(path):
        return []
    T = pd.read_csv(path)
    T = T[(T.book == "fanduel") & T.proyeccion.notna()].sort_values("ts").drop_duplicates(["game_id", "stat", "jugador"], keep="last")
    G, out = games.set_index("game_id"), []
    for gid, x in T.groupby("game_id"):
        g = G.loc[gid]
        if pd.isna(g.home_score):
            continue
        S = pw[pw.game_id == gid].set_index("player_id")
        E = {} if len(S) else _espn(g.get("espn"))
        sn = ex[(ex.game_id == gid) & ex.snap_pct.notna()] if ex is not None else None
        jugo = set(sn[sn.snap_pct > 0].player_id) if sn is not None and len(sn) else None
        L = []
        for r in x.itertuples():
            td = r.stat == "anytd"
            if len(S) and r.player_id in S.index:
                s = S.loc[r.player_id]
                real = s.fillna(0)["rushing_tds"] + s.fillna(0)["receiving_tds"] if td else (0 if pd.isna(s[r.stat]) else s[r.stat])
            elif norm(r.jugador) in E:
                real = E[norm(r.jugador)].get("td" if td else r.stat, 0)
            else:  # sin estadísticas: 0 si tuvo jugadas; anulada si no jugó; si aún no se sabe, por confirmar
                real = 0 if jugo and r.player_id in jugo else None
            d = {"jug": r.jugador, "eq": r.equipo, "stat": r.stat, "linea": r.linea, "proy": round(r.proyeccion, 1 if "yards" in r.stat else 2)}
            if td:
                d.update(p=r.p_modelo, momio=r.over)
            else:
                if pd.isna(r.over) or pd.isna(r.under):
                    continue
                eo, eu = r.p_modelo * (1 + paga(r.over)) - 1, (1 - r.p_modelo) * (1 + paga(r.under)) - 1
                ov = eo >= eu
                d.update(lado="Over" if ov else "Under", momio=r.over if ov else r.under, ev=round(max(eo, eu), 4),
                         p=round(r.p_modelo if ov else 1 - r.p_modelo, 4))
            if real is not None:
                d["real"] = int(real)
                if not td:
                    dif = (real - r.linea) * (1 if d["lado"] == "Over" else -1)
                    d["ok"] = None if dif == 0 else bool(dif > 0)
                    d["gan"] = 0 if dif == 0 else round(paga(d["momio"]), 4) if dif > 0 else -1
            elif jugo is not None:
                d["no"] = 1
            L.append(d)
        out.append({"id": gid, "sem": int(g.week), "local": g.home_team, "visita": g.away_team, "pl": int(g.home_score),
                    "pv": int(g.away_score), "ts": x.ts.max(), "props": L})
    return out
