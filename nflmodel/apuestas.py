"""Reparto de apuestas y de dinero por partido (BetMGM). Solo informativo: el modelo no lo usa.

Se captura a mano en data/apuestas_dinero.csv (semanas 1 a 15 de 2026: imágenes que dio el usuario el 28-dic, con hora aproximada; una fila por partido y consulta; no borrar las viejas:
sirven para medir después si el reparto ayuda). Porcentajes del visitante en spread (sp_) y ganador
(ml_), y del over en el total (ov_): _b = % de apuestas, _d = % del dinero. El spread es el del visitante.
"""
import os

import pandas as pd

RUTA = "data/apuestas_dinero.csv"


def para_pagina(ids, ruta=RUTA, games=None):
    if not os.path.exists(ruta):
        return {}
    T = pd.read_csv(ruta)
    pct = ["sp_b", "sp_d", "ov_b", "ov_d", "ml_b", "ml_d"]
    malo = T[(T[pct] < 0).any(axis=1) | (T[pct] > 100).any(axis=1)]
    if len(malo):
        raise ValueError(f"Porcentajes fuera de 0-100: {list(malo.game_id)}")
    T = T[T.game_id.isin(set(ids))].sort_values("ts").drop_duplicates("game_id", keep="last")
    out = {r["game_id"]: {k: (None if pd.isna(v) else v) for k, v in r.items() if k != "game_id"} for r in T.to_dict("records")}
    if games is not None:
        G = games.set_index("game_id")
        for r in T.itertuples():
            out[r.game_id]["pat"] = patrones(r, G.loc[r.game_id])
    return out


# Patrones en vigilancia. Se encontraron en las semanas 1 a 16 de 2026 revisando unas 50 combinaciones, así que ese
# récord está inflado: la prueba es lo que hagan desde la semana 17. NO cambiar las reglas (28-dic-2026).
PATRONES = {"ml_nodiv": "Ganador: más dinero, partido no divisional",
            "tot_juntos": "Total: dinero y apuestas del mismo lado",
            "sp15_temprano": "Spread: 15+ puntos más dinero que apuestas, domingo temprano",
            "sp_opuestos": "Spread: dinero de un lado y apuestas del otro"}
PRUEBA_DESDE = (2026, 17)


def patrones(r, g) -> list:
    """Lados que cumplen cada patrón. r: fila de apuestas_dinero.csv; g: partido."""
    a, h, out = g.away_team, g.home_team, []
    lado = lambda p, x, y: x if p > 50 else y
    if g.div_game != 1 and r.ml_d != 50:
        out.append({"id": "ml_nodiv", "k": "ml", "lado": lado(r.ml_d, a, h)})
    if (r.ov_d - 50) * (r.ov_b - 50) > 0:
        out.append({"id": "tot_juntos", "k": "tot", "lado": lado(r.ov_d, "Over", "Under")})
    hora = int(str(g.gametime)[:2]) if pd.notna(g.gametime) else 13
    if abs(r.sp_d - r.sp_b) >= 15 and pd.Timestamp(g.gameday).dayofweek == 6 and hora < 15:      # hora del Este
        out.append({"id": "sp15_temprano", "k": "sp", "lado": a if r.sp_d > r.sp_b else h})
    if (r.sp_d - 50) * (r.sp_b - 50) < 0:
        out.append({"id": "sp_opuestos", "k": "sp", "lado": lado(r.sp_d, a, h)})
    for x in out:
        x["linea"] = None if x["k"] == "ml" else float(r.tot) if x["k"] == "tot" else float(r.sp if x["lado"] == a else -r.sp)
    return out


def _califica(p, r, g) -> dict:
    m, t = g.away_score - g.home_score, g.away_score + g.home_score
    v = p["lado"] == g.away_team
    res = (m if v else -m) if p["k"] == "ml" else (m if v else -m) + p["linea"] if p["k"] == "sp" else (t - p["linea"]) * (1 if p["lado"] == "Over" else -1)
    o = (r.mlv if v else r.mll) if p["k"] == "ml" else -110
    return {**p, "ok": None if res == 0 else bool(res > 0), "gan": 0 if res == 0 else round(100 / -o if o < 0 else o / 100, 4) if res > 0 else -1}


def _prob(o):
    return 100 / (100 + o) if o > 0 else -o / (100 - o)


def registro(games: pd.DataFrame, ruta: str = RUTA) -> list:
    """Partidos terminados: a qué lado iba la mayoría del dinero y de las apuestas, y si ese lado ganó.
    Se califica con la línea de BetMGM de la imagen. ok: True, False o None (push). Reparto 50/50: no hay lado."""
    if not os.path.exists(ruta):
        return []
    from .registro import _inicio
    G, out = games.set_index("game_id"), []
    T = pd.read_csv(ruta).sort_values("ts")
    for gid, x in T.groupby("game_id"):
        if gid not in G.index or pd.isna(G.loc[gid].home_score):
            continue
        g = G.loc[gid]
        x = x[pd.to_datetime(x.ts, utc=True) < _inicio(g)]      # solo lo que se vio antes del partido
        if x.empty:
            continue
        r, a, h = x.iloc[-1], g.away_team, g.home_team
        m, t = g.away_score - g.home_score, g.away_score + g.home_score
        M = []
        for k, b, d, res, lados, mov in (("ml", r.ml_b, r.ml_d, m, (a, h), _prob(r.mlv) - _prob(r.mlv_ap)),
                                         ("sp", r.sp_b, r.sp_d, m + r.sp, (a, h), r.sp_ap - r.sp),
                                         ("tot", r.ov_b, r.ov_d, t - r.tot, ("Over", "Under"), r.tot - r.tot_ap)):
            if pd.isna(b) or pd.isna(d):
                continue
            ok = lambda p: None if res == 0 else bool((p > 50) == (res > 0))
            lado = lambda p: None if p == 50 else {"lado": lados[0] if p > 50 else lados[1], "pct": int(max(p, 100 - p)), "ok": ok(p)}
            q = {"k": k, "din": lado(d), "ap": lado(b), "linea": None if k == "ml" else float(r.sp if k == "sp" else r.tot)}
            if abs(d - b) >= 15:       # del lado con más dinero que apuestas, las apuestas son en promedio más grandes
                q["dif"] = {"lado": lados[0] if d > b else lados[1], "ok": None if res == 0 else bool((d > b) == (res > 0))}
            if k == "ml":
                q["fav"] = {"lado": a if r.mlv < r.mll else h, "ok": None if m == 0 else bool((r.mlv < r.mll) == (m > 0))}
                gana = lambda o: round(100 / -o if o < 0 else o / 100, 4)
                for x_ in ("din", "ap", "dif", "fav"):      # unidades al momio de la imagen
                    if q.get(x_):
                        q[x_]["gan"] = 0 if m == 0 else gana(r.mlv if q[x_]["lado"] == a else r.mll) if q[x_]["ok"] else -1
            if k == "sp" and d > 50 and r.sp == r.sp_ap:
                q["quieta"] = ok(d)
            if k == "tot":
                q["under"] = None if res == 0 else bool(res < 0)
            if mov and d != 50:
                q["sigue"] = bool((mov > 0) == (d > 50))
            M.append(q)
        out.append({"id": gid, "sem": int(g.week), "local": h, "visita": a, "pl": int(g.home_score), "pv": int(g.away_score), "ts": r.ts, "m": M,
                    "prueba": (int(g.season), int(g.week)) >= PRUEBA_DESDE, "pat": [_califica(p, r, g) for p in patrones(r, g)]})
    return out
