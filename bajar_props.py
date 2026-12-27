"""Baja momios de props de los partidos indicados (The Odds API: 1 crédito por mercado y partido, 6 en total).

Uso:  python bajar_props.py SF_KC NE_NYJ        # solo cuando el usuario lo pida
      python bajar_props.py SF_KC --json f.json # usa una respuesta ya guardada, sin gastar créditos
Guarda todo en data/props_lineas.csv (para medir después el modelo contra las líneas reales) y las de FanDuel en
data/semillas/, de donde las toma la página.
"""
import argparse
import json
import os
import re
import urllib.request

import numpy as np
import pandas as pd

from nflmodel.betting import no_vig
from nflmodel.data import load_games
from nflmodel.momios import _team_map, api_key
from nflmodel.props import _logit, prop_probs

API = "https://api.the-odds-api.com/v4/sports/americanfootball_nfl/events"
MERC = {"player_pass_yds": "passing_yards", "player_pass_tds": "passing_tds", "player_rush_yds": "rushing_yards",
        "player_reception_yds": "receiving_yards", "player_receptions": "receptions", "player_anytime_td": "anytd"}
norm = lambda s: re.sub(r"[^a-z]", "", re.sub(r"\b(jr|sr|ii|iii|iv)\b\.?", "", s.lower()))


def p_over(e, L):
    """P(over) del modelo sin contar el push; en anotador de TD, P(sí)."""
    if e["tipo"] == "bin":
        a, b = e["cal"]
        return float(1 / (1 + np.exp(-(a + b * _logit(e["p"])))))
    o, _, pp = prop_probs(e, e["cal"], L)
    return o / (1 - pp)


def tabla(J, gid, props):
    P = {norm(p["nombre"]): (t, p) for t, L in props.get(gid, {}).items() for p in L}
    rows = []
    for b in J["bookmakers"]:
        for m in b["markets"]:
            d = {}
            for o in m["outcomes"]:
                d.setdefault((o["description"], o.get("point", 0.5)), {})[o["name"]] = o["price"]
            for (jug, L), x in d.items():
                ov, un = x.get("Over", x.get("Yes")), x.get("Under", x.get("No"))
                t, p = P.get(norm(jug), (None, None))
                e = next((q for q in p["props"] if q["stat"] == MERC[m["key"]]), None) if p else None
                rows.append({"game_id": gid, "ts": m["last_update"], "book": b["key"], "stat": MERC[m["key"]], "jugador": jug,
                             "player_id": p["id"] if p else None, "equipo": t, "linea": L, "over": ov, "under": un,
                             "p_justa": round(float(no_vig(ov, un)), 4) if ov is not None and un is not None else None,
                             "proyeccion": e["media"] if e else None, "p_modelo": round(p_over(e, L), 4) if e else None,
                             "nota": (p or {}).get("rol_nuevo")})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("partidos", nargs="*")
    ap.add_argument("--recalcula", action="store_true", help="actualiza el registro con las proyecciones actuales, sin créditos")
    ap.add_argument("--json")
    a = ap.parse_args()
    g = load_games("data/games.csv")
    h = open("web/modelo_nfl.html", encoding="utf-8").read()
    D = json.JSONDecoder().raw_decode(h[h.index("const DATA =") + 12:].lstrip())[0]
    if a.recalcula:
        return recalcula(D, g)
    pend = g[g.home_score.isna()]
    ev = None
    for q in a.partidos:
        r = pend[pend.game_id.str.endswith("_" + q)].sort_values("gameday").iloc[0]
        if a.json:
            J = json.load(open(a.json))
        else:
            k = api_key()
            if ev is None:
                ev = json.load(urllib.request.urlopen(f"{API}?apiKey={k}"))      # gratis
            tm = _team_map()
            e = next(x for x in ev if tm.get(x["home_team"]) == r.home_team and tm.get(x["away_team"]) == r.away_team)
            res = urllib.request.urlopen(f"{API}/{e['id']}/odds?apiKey={k}&regions=us&oddsFormat=american&markets={','.join(MERC)}")
            J = json.load(res)
            print("créditos restantes", res.headers.get("x-requests-remaining"))
        T = tabla(J, r.game_id, D["props"])
        f = "data/props_lineas.csv"
        old = pd.read_csv(f) if os.path.exists(f) else pd.DataFrame()
        pd.concat([old, T], ignore_index=True).drop_duplicates(["game_id", "ts", "book", "stat", "jugador", "linea"], keep="last").to_csv(f, index=False)
        guarda_semilla(T, r.game_id)


def guarda_semilla(T, gid):
    """Momios de FanDuel de un partido, para la página."""
    F = T[(T.book == "fanduel") & T.proyeccion.notna()]
    pr = {f"{gid}|{x.player_id}|{x.stat}": {"L": None if x.stat == "anytd" else x.linea, "oo": x.over,
          "ou": None if pd.isna(x.under) else x.under, "edit": True} for x in F.itertuples()}
    ts = F.ts.max()
    os.makedirs("data/semillas", exist_ok=True)
    json.dump({"id": f"fanduel_{ts}_{gid}_{len(pr)}", "game_id": gid, "ts": ts, "props": pr, "faltan": []},
              open(f"data/semillas/{gid}.semilla.json", "w"), indent=0)
    print(gid, len(T), "líneas ·", len(pr), "de FanDuel en la página")


def recalcula(D, g, f="data/props_lineas.csv"):
    """Vuelve a poner en el registro lo que proyecta la página actual, solo en partidos que no han empezado (sin créditos)."""
    from nflmodel.registro import _inicio
    if not os.path.exists(f):
        return
    T, now = pd.read_csv(f), pd.Timestamp.now("UTC")
    ko = {r["game_id"]: _inicio(pd.Series(r)) for r in g[g.game_id.isin(set(T.game_id))].to_dict("records")}
    P = {(gid, norm(p["nombre"])): (t, p) for gid, x in D["props"].items() for t, L in x.items() for p in L}
    for i, x in T.iterrows():
        if now >= ko[x.game_id]:
            continue
        t, p = P.get((x.game_id, norm(x.jugador)), (None, None))
        e = next((q for q in p["props"] if q["stat"] == x.stat), None) if p else None
        T.loc[i, ["player_id", "equipo", "proyeccion", "p_modelo"]] = [p["id"] if p else None, t, e["media"] if e else None,
                                                                     round(p_over(e, x.linea), 4) if e else None]
    T.to_csv(f, index=False)
    for gid in ko:
        if now < ko[gid]:
            Z = T[T.game_id == gid]
            guarda_semilla(Z.sort_values("ts").drop_duplicates(["book", "stat", "jugador"], keep="last"), gid)




if __name__ == "__main__":
    main()
