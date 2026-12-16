"""Registro de lo que predijo el modelo en ganador (ML), spread y total, y si acertó.

Dos fuentes:
- "en vivo": lo que la página mostraba antes del partido (se guarda en data/registro.json cada
  vez que se genera la página; la última versión antes del inicio es la que cuenta).
- "reconstruido": partidos de la temporada jugados antes de existir el registro.

Regla de "en vivo": se conserva la PRIMERA predicción hecha cuando ambos equipos ya jugaron su
partido anterior (antes de eso es "preliminar" y se reemplaza). Solo se reemplaza después si
cambia el QB titular de alguno de los dos equipos. Se predicen con
  un modelo entrenado SOLO con temporadas anteriores y los ratings previos a cada semana,
  contra la línea de cierre: el modelo no conocía esos resultados.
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
    for v in rec.get("valor", []):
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
    for v in rec.get("valor", []):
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


def import_snapshot(tbl: pd.DataFrame, ts: str, games: pd.DataFrame, path=PATH) -> int:
    """Agrega predicciones guardadas antes (p. ej. salidas/predicciones_*.csv) como "en vivo".
    Reemplaza lo registrado después para esos partidos (gana la más antigua)."""
    reg = load(path)
    t = tbl.copy()
    t["gameday"] = pd.to_datetime(t["gameday"])
    n = 0
    for gid, rec in picks(t, games=games).items():
        old = reg.get(gid)
        if old is not None and old.get("registrado", "9999") <= ts:
            continue
        rec.update(fuente="en vivo", registrado=ts, preliminar=False)
        reg[gid] = rec
        n += 1
    save(reg, path)
    return n


def load(path=PATH) -> dict:
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    return {}


def save(reg: dict, path=PATH):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(reg, f, ensure_ascii=False, indent=0)


def update(games: pd.DataFrame, long: pd.DataFrame, live_tbl: pd.DataFrame | None, season: int, line_cols) -> list:
    """Actualiza el registro y devuelve la lista para la página (temporada `season`)."""
    from .model import NFLModel

    reg = load()
    played = games[games.home_score.notna()].set_index("game_id")
    pend = games[games.home_score.isna()]
    # 1) guarda las predicciones en vivo de partidos aún no jugados
    if live_tbl is not None and len(live_tbl):
        now = pd.Timestamp.now("UTC").strftime("%Y-%m-%dT%H:%MZ")
        for gid, rec in picks(live_tbl, games=games).items():
            if gid in played.index:
                continue  # ya se jugó: se conserva lo registrado antes
            g = pend[pend.game_id == gid].iloc[0]
            before = pend[(pend.gameday < g.gameday) & (pend.game_id != gid)]
            prelim = bool(((before.home_team.isin([g.home_team, g.away_team])) |
                           (before.away_team.isin([g.home_team, g.away_team]))).any())
            rec.update(fuente="en vivo", registrado=now, preliminar=prelim)
            old = reg.get(gid)
            if old is None or old.get("preliminar"):
                reg[gid] = rec
            elif old.get("qb") != rec.get("qb"):
                rec["nota"] = "actualizado por cambio de QB"
                reg[gid] = rec
    save(reg)
    # 2) reconstruye los partidos de la temporada sin registro en vivo (walk-forward)
    miss = [gid for gid in played.index if gid.startswith(f"{season}_") and (gid not in reg or reg[gid].get("preliminar"))]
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
        rec = reg.get(gid) or retro.get(gid)
        if not gid.startswith(f"{season}_"):
            continue
        if rec.get("preliminar") and gid in played.index and rec.get("fuente") == "en vivo":
            rec = retro.get(gid) or rec
        if gid in played.index:
            out.append(grade(rec, played.loc[gid]))
        else:
            out.append(rec)  # pendiente (se muestra sin resultado)
    return sorted(out, key=lambda r: (r["sem"], r["fecha"], r["id"]))
