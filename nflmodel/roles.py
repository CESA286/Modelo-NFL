"""Uso esperado de cada jugador (RB, WR/TE) según QUIÉN juega hoy con él.

El promedio reciente se equivoca cuando cambia la alineación: si regresa el titular, el suplente conserva su
promedio de cuando lo cubrió; si faltan receptores, los demás no reciben sus pases. Aquí se agregan al modelo
de props: participación repartida solo entre los que juegan, competencia activa, uso del último partido, uso en
partidos con el mismo líder y uso en partidos sin los que faltan hoy.
Prueba 27-dic-2026 (2021-2026, solo con lo que se sabe antes del partido): yardas por tierra 23.26 -> 22.51 de
error medio y, cuando regresa el titular, 19.63 -> 14.40; yardas de recepción 24.00 -> 23.66 y 19.62 -> 17.96.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

HL, VENT = 3.0, 34      # vida media en partidos; hasta cuántas semanas atrás cuenta un compañero


def _ew(v, hl):
    w = 0.5 ** (np.arange(len(v))[::-1] / hl); k = ~np.isnan(v)
    return float((v[k] * w[k]).sum() / w[k].sum()) if k.any() else np.nan


def rol(pw, d, ex, activos=None):
    """Uso esperado según QUIÉN juega hoy. activos: {(game_id, team): set(ids)} para partidos por jugar."""
    s = pw.merge(ex[["game_id", "player_id", "snap_pct"]], on=["game_id", "player_id"], how="outer", indicator=True)
    # quien tuvo jugadas pero ninguna estadística también cuenta (0 targets / 0 acarreos)
    gm = pw.drop_duplicates(["game_id", "team"])[["game_id", "team", "season", "week", "t"]]
    pt = pw.sort_values("t").drop_duplicates(["player_id", "season"], keep="last").set_index(["player_id", "season"])[["team", "grp"]]
    s["season"] = s.season.fillna(s.game_id.str[:4].astype(int)).astype(int)
    f = s.team.isna()
    ix = pd.MultiIndex.from_frame(s.loc[f, ["player_id", "season"]])
    s.loc[f, "team"] = pt.team.reindex(ix).values; s.loc[f, "grp"] = pt.grp.reindex(ix).values
    s = s.dropna(subset=["team", "grp"]); s = s[s.grp != "QB"]
    s = s.drop(columns=["t", "week"]).merge(gm[["game_id", "team", "t"]], on=["game_id", "team"])
    tm = pw.groupby(["game_id", "team"])[["targets", "carries"]].sum().rename(columns={"targets": "TT", "carries": "TC"}).reset_index()
    s = s.merge(tm, on=["game_id", "team"]); s["ts"] = s.targets.fillna(0) / s.TT; s["cs"] = s.carries.fillna(0) / s.TC
    s = s[(s.snap_pct.fillna(1) > 0)].sort_values("t")
    H = {k: (g.t.values, g.ts.values, g.cs.values, g.game_id.values, g.grp.iloc[-1]) for k, g in s.groupby(["team", "player_id"])}
    act = s.groupby(["game_id", "team"]).player_id.apply(set).to_dict()
    porteam = {}
    for t_, p_ in H:
        porteam.setdefault(t_, []).append(p_)
    act_all = {**act, **(activos or {})}
    rows = d[d.grp != "QB"][["game_id", "team", "player_id", "t"]].drop_duplicates(["game_id", "team", "player_id"])
    out = []
    for (gid, team, t), x in rows.groupby(["game_id", "team", "t"]):
        A = act_all.get((gid, team))
        if A is None:
            continue
        base = {}
        for p in porteam.get(team, []):
            T, ts, cs, G, grp = H[(team, p)]; k = np.searchsorted(T, t)
            i = np.where(T[:k] >= t - VENT)[0]
            if len(i) == 0: continue
            base[p] = (_ew(ts[i][-8:], HL), _ew(cs[i][-8:], HL), grp, i[-8:])
        on = [p for p in base if p in A]
        ST, SC = sum(base[p][0] for p in on), sum(base[p][1] for p in on)
        # líder de cada mercado entre los demás
        for p in x.player_id:
            o = [q for q in on if q != p]
            lt = max(o, key=lambda q: base[q][0], default=None)
            rb = [q for q in o if base[q][2] == "RB"]; lc = max(rb, key=lambda q: base[q][1], default=None)
            r = dict(game_id=gid, team=team, player_id=p, comp_t=sum(base[q][0] for q in o), comp_c=sum(base[q][1] for q in o),
                     max_c=base[lc][1] if lc else 0.0, max_t=base[lt][0] if lt else 0.0)
            if p in base:
                b = base[p]; T, ts, cs, G, _ = H[(team, p)]
                r["n_t"] = b[0] / max(ST, 0.35); r["n_c"] = b[1] / max(SC, 0.35)
                r["u_t"], r["u_c"] = ts[b[3][-1]], cs[b[3][-1]]                       # último partido
                r["u2_t"], r["u2_c"] = np.mean(ts[b[3][-2:]]), np.mean(cs[b[3][-2:]])  # últimos dos
                # partidos previos en que el líder de hoy estuvo igual que hoy (jugando)
                def con(l, v):
                    if l is None: return np.nan
                    j = [z for z in b[3] if l in act.get((G[z], team), ())]
                    return _ew(v[j], HL) if j else np.nan
                r["con_c"], r["con_t"] = con(lc, cs), con(lt, ts)
                # sin los que faltan hoy: compañeros con uso que no juegan
                gone = [q for q in base if q not in A and q != p and (base[q][0] >= .1 or base[q][1] >= .15) and H[(team, q)][0][base[q][3][-1]] >= t - 8]
                r["fal_t"], r["fal_c"] = sum(base[q][0] for q in gone), sum(base[q][1] for q in gone)
                j = [z for z in b[3] if gone and not any(q in act.get((G[z], team), ()) for q in gone)]
                r["sin_t"], r["sin_c"] = (_ew(ts[j], HL), _ew(cs[j], HL)) if j else (np.nan, np.nan)
            out.append(r)
    R = pd.DataFrame(out)
    d = d.merge(R, on=["game_id", "team", "player_id"], how="left")
    d["exp_t"] = d.n_t * d.e_tm_targets; d["exp_c"] = d.n_c * d.e_tm_carries
    return d


F_T = ["comp_t", "max_t", "n_t", "u_t", "u2_t", "con_t", "fal_t", "sin_t", "exp_t"]
F_C = ["comp_c", "max_c", "n_c", "u_c", "u2_c", "con_c", "fal_c", "sin_c", "exp_c"]
