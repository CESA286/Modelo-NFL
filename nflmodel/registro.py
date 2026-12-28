"""Registro de lo que MOSTRÓ LA PÁGINA en ganador (ML), spread y total, y si acertó.

Regla (26-dic-2026): cuenta la ÚLTIMA versión publicada antes del inicio del partido, tal como se vio
(casa FanDuel, ancla Pinnacle), calculada por nflmodel/pagina.py. Al empezar el partido queda congelada.
- `exacto: true`  = es lo que mostró la página. Solo estos cuentan en los récords y en el análisis.
- `exacto: false` = semanas de las que no se conserva la versión publicada (9, 10, 12 y partes de otras):
  se guardaron contra la línea de consenso y pueden diferir de lo que se vio.
- "reconstruido"  = antes de existir el registro: modelo entrenado solo con temporadas anteriores, contra el cierre.
- `senal` = señales tempranas (desde el 26-dic-2026): la proyección difiere 2+ puntos de la línea en una versión
  publicada con los dos equipos ya sin partidos pendientes y a más tardar el martes anterior al juego.
  Se guardan una sola vez, con la línea y el momio de ese momento, y ya no se tocan aunque la línea se mueva.
- `valor` = regla anterior (EV >= 3%); se conserva en las semanas en que se mostró, ya no se generan nuevas.
- `primera` = la primera versión de la semana; solo se usa para medir el CLV y mostrar si el pick cambió.
"""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

from .betting import bet_candidates

PATH = "data/registro.json"
MIN_EV = 0.03


def _f(x):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else float(x)


def _odds(x, default=-110.0):
    return float(x) if pd.notna(x) else default


def picks(tbl: pd.DataFrame, min_ev: float = MIN_EV, games: pd.DataFrame | None = None) -> dict:
    """Predicción por partido a partir de NFLModel.game_table (modo mercado)."""
    B = bet_candidates(tbl, min_ev=-1)
    qb = {} if games is None else games.set_index("game_id")[["home_qb_name", "away_qb_name"]].to_dict("index")
    out = {}
    for _, r in tbl.iterrows():
        h, a = r.home_team, r.away_team
        rec = {"id": r.game_id, "temp": int(r.season), "sem": int(r.week), "local": h, "visita": a,
               "fecha": pd.Timestamp(r.gameday).strftime("%Y-%m-%d")}
        p = float(r.p_home_win)
        fav_home = pd.notna(r.get("spread_line")) and r.spread_line > 0
        rec["ml"] = {"pick": h if p >= 0.5 else a, "p": round(max(p, 1 - p), 4),
                     "fav_mercado": (h if fav_home else a) if pd.notna(r.get("spread_line")) and r.spread_line != 0 else None,
                     "local": bool(p >= 0.5),
                     "momio": _f(r.get("home_moneyline") if p >= 0.5 else r.get("away_moneyline"))}
        q = qb.get(r.game_id, {})
        rec["qb"] = {"local": q.get("home_qb_name"), "visita": q.get("away_qb_name")}
        if pd.notna(r.get("spread_line")) and pd.notna(r.get("p_home_cover")):
            pc, pp = float(r.p_home_cover), float(r.p_spread_push)
            pa = 1 - pc - pp
            home = pc >= pa
            rec["sp"] = {"pick": h if home else a, "linea": round(float(-r.spread_line if home else r.spread_line), 1),
                         "p": round(pc if home else pa, 4), "push": round(pp, 4),
                         "momio": _odds(r.get("home_spread_odds") if home else r.get("away_spread_odds")),
                         "dif": _f(round(abs(r.pred_margin - r.spread_line), 2)) if pd.notna(r.get("pred_margin")) else None,
                         "linea_fav": float(abs(r.spread_line))}
        if pd.notna(r.get("total_line")) and pd.notna(r.get("p_over")):
            po, pp = float(r.p_over), float(r.p_total_push)
            pu = 1 - po - pp
            rec["tot"] = {"pick": "Over" if po >= pu else "Under", "linea": float(r.total_line),
                          "p": round(max(po, pu), 4), "push": round(pp, 4),
                          "momio": _odds(r.get("over_odds") if po >= pu else r.get("under_odds")),
                          "dif": _f(round(abs(r.pred_total - r.total_line), 2)) if pd.notna(r.get("pred_total")) else None}
        vb = B[(B.game_id == r.game_id) & (B.ev >= min_ev) & B.market.isin(["moneyline", "spread", "total"])]
        rec["valor"] = [{"mercado": b.market, "pick": b.pick, "linea": _f(b.line), "momio": float(b.odds),
                         "p": round(float(b.p_win), 4), "ev": round(float(b.ev), 4)} for b in vb.itertuples()]
        out[r.game_id] = rec
    return out


def grade(rec: dict, g: pd.Series) -> dict:
    """Agrega resultado: ok = True/False, o None si fue push."""
    hs, as_ = float(g.home_score), float(g.away_score)
    h, a = rec["local"], rec["visita"]
    pts = {h: hs, a: as_}
    rec = json.loads(json.dumps(rec))
    rec["pl"], rec["pv"] = int(hs), int(as_)
    # líneas de cierre desde el punto de vista de cada elección (para CLV)
    def close_side(market, pick):
        home = pick == h
        if market in ("ml", "moneyline"):
            return {"cierre_momio": _f(g.home_moneyline if home else g.away_moneyline),
                    "cierre_otro": _f(g.away_moneyline if home else g.home_moneyline)}
        if market in ("sp", "spread"):
            return {"cierre_linea": _f(-g.spread_line if home else g.spread_line),
                    "cierre_momio": _f(g.home_spread_odds if home else g.away_spread_odds)}
        over = pick == "Over"
        return {"cierre_linea": _f(g.total_line), "cierre_momio": _f(g.over_odds if over else g.under_odds)}
    for k in ("ml", "sp", "tot"):
        if k in rec:
            rec[k].update(close_side(k, rec[k]["pick"]))
        if k in rec.get("primera", {}):
            rec["primera"][k].update(close_side(k, rec["primera"][k]["pick"]))
    for v in rec.get("valor", []) + rec.get("senal", []):
        v.update(close_side(v["mercado"], v["pick"]))
    m = rec["ml"]
    m["ok"] = None if hs == as_ else (pts[m["pick"]] > pts[a if m["pick"] == h else h])
    if "sp" in rec:
        s = rec["sp"]
        other = a if s["pick"] == h else h
        x = pts[s["pick"]] - pts[other] + s["linea"]
        s["ok"] = None if x == 0 else x > 0
    if "tot" in rec:
        t = rec["tot"]
        x = (hs + as_) - t["linea"]
        t["ok"] = None if x == 0 else (x > 0) == (t["pick"] == "Over")
    for v in rec.get("senal", []):      # puntos que se movió la línea a favor de la señal
        if v.get("cierre_linea") is not None:
            v["mov"] = round((v["linea"] - v["cierre_linea"]) * (-1 if v["pick"] == "Over" else 1), 1)
    for v in rec.get("valor", []) + rec.get("senal", []):
        if v["mercado"] == "moneyline":
            other = a if v["pick"] == h else h
            x = pts[v["pick"]] - pts[other]
        elif v["mercado"] == "spread":
            other = a if v["pick"] == h else h
            x = pts[v["pick"]] - pts[other] + v["linea"]
        else:
            x = (hs + as_ - v["linea"]) * (1 if v["pick"] == "Over" else -1)
        dec = 1 + v["momio"] / 100 if v["momio"] > 0 else 1 + 100 / abs(v["momio"])
        v["ok"] = None if x == 0 else x > 0
        v["ganancia"] = 0.0 if x == 0 else round(dec - 1, 4) if x > 0 else -1.0
    return rec


def load(path=PATH) -> dict:
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    return {}


def save(reg: dict, path=PATH):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(reg, f, ensure_ascii=False, indent=0)


def _inicio(g) -> pd.Timestamp:
    hora = str(g.gametime)[:5] if pd.notna(g.get("gametime")) else "13:00"
    return pd.Timestamp(f"{pd.Timestamp(g.gameday):%Y-%m-%d} {hora}", tz="America/New_York").tz_convert("UTC")


def es_temprana(g, ts: pd.Timestamp) -> bool:
    """True hasta el final del martes (hora del Este) anterior al partido."""
    return ts < fin_temprana(g)


def fin_temprana(g) -> pd.Timestamp:
    d = pd.Timestamp(g.gameday).tz_localize(None).normalize()
    martes = d - pd.Timedelta(days=((d.weekday() - 1) % 7) or 7)
    return (martes + pd.Timedelta(days=1)).tz_localize("America/New_York").tz_convert("UTC")


def _resumen(rec: dict) -> dict:
    return json.loads(json.dumps({k: rec[k] for k in ("ml", "sp", "tot", "registrado") if k in rec}))


def anota(reg: dict, rec: dict, ts: pd.Timestamp, preliminar: bool, temprana: bool = False):
    """Guarda en el registro lo que mostró la página en `ts` (antes del inicio)."""
    rec = dict(rec, fuente="en vivo", exacto=True, preliminar=preliminar, registrado=ts.strftime("%Y-%m-%dT%H:%MZ"))
    old = reg.get(rec["id"])
    hoy, rec["senal"] = rec.get("senal", []), list((old or {}).get("senal", []))
    if temprana and not preliminar:
        ya = {x["mercado"] for x in rec["senal"]}
        rec["senal"] += [dict(x, ts=rec["registrado"]) for x in hoy if x["mercado"] not in ya]
    if old and old.get("valor") and not old.get("preliminar"):
        rec["valor"] = old["valor"]      # lo que sí se mostró con la regla anterior no se borra
    prim = old.get("primera") if old and old.get("exacto") and not old.get("preliminar") else None
    if not preliminar:
        rec["primera"] = prim or _resumen(rec)
    if old and old.get("qb") and rec.get("qb") and not old.get("preliminar") and old["qb"] != rec["qb"]:
        rec["nota"] = "cambió el QB titular"
    elif old and old.get("nota") == "cambió el QB titular":
        rec["nota"] = old["nota"]
    reg[rec["id"]] = rec


def es_preliminar(games_pend: pd.DataFrame, g) -> bool:
    """True si alguno de los dos equipos todavía tiene un partido antes de este."""
    b = games_pend[(games_pend.gameday < g.gameday) & (games_pend.game_id != g.game_id)]
    eq = [g.home_team, g.away_team]
    return bool((b.home_team.isin(eq) | b.away_team.isin(eq)).any())


def datos_completos(long: pd.DataFrame, g) -> bool:
    """True si ya están las estadísticas (EPA) del último partido de los dos equipos."""
    x = long[long.team.isin([g.home_team, g.away_team]) & long.points.notna()].sort_values("t").groupby("team").tail(1)
    return len(x) == 2 and bool(x.off_epa.notna().all())


def update(games: pd.DataFrame, long: pd.DataFrame, mostrados: dict, season: int, line_cols) -> list:
    """`mostrados`: {game_id: picks de la página} (nflmodel.pagina). Devuelve la lista para la página."""
    from .model import NFLModel

    reg = load()
    played = games[games.home_score.notna()].set_index("game_id")
    pend = games[games.home_score.isna()]
    now = pd.Timestamp.now("UTC")
    # 1) lo que muestra la página ahora, solo de partidos que no han empezado
    for g in pend[pend.game_id.isin(set(mostrados))].to_dict("records"):
        g = pd.Series(g)
        if now < _inicio(g):
            anota(reg, mostrados[g.game_id], now, es_preliminar(pend, g), es_temprana(g, now) and datos_completos(long, g))
    save(reg)
    # 2) reconstruye los partidos de la temporada sin registro en vivo (walk-forward)
    sirve = lambda gid: gid in reg and (reg[gid].get("exacto") or not reg[gid].get("preliminar"))
    miss = [gid for gid in played.index if gid.startswith(f"{season}_") and not sirve(gid)]
    retro = {}
    if miss:
        lines = games[line_cols]
        tr = long[(long.season >= 2007) & (long.season < season)]
        m = NFLModel().fit(tr, lines)
        te = long[long.game_id.isin(miss)]
        retro = picks(m.game_table(te, lines), games=games)
        for r in retro.values():
            r["fuente"] = "reconstruido"
    out = []
    for gid in sorted(set(reg) | set(retro)):
        if not gid.startswith(f"{season}_"):
            continue
        rec = reg[gid] if sirve(gid) or gid not in played.index else retro.get(gid) or reg[gid]
        out.append(grade(rec, played.loc[gid]) if gid in played.index else rec)
    return sorted(out, key=lambda r: (r["sem"], r["fecha"], r["id"]))
