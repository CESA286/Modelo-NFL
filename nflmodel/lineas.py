"""Historial de líneas: cada vez que se actualizan los datos se guarda una "foto" de las líneas
de los partidos pendientes (solo si cambiaron), y al jugarse se agrega la línea de cierre.

data/lineas_historial.csv: game_id, ts (UTC), tipo (foto | cierre), spread_line, total_line, momios.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

COLS = ["spread_line", "total_line", "home_moneyline", "away_moneyline",
        "home_spread_odds", "away_spread_odds", "over_odds", "under_odds"]
PATH = "data/lineas_historial.csv"


def now_utc() -> str:
    return pd.Timestamp.now("UTC").strftime("%Y-%m-%dT%H:%MZ")


def _load(path=PATH) -> pd.DataFrame:
    if os.path.exists(path):
        return pd.read_csv(path)
    return pd.DataFrame(columns=["game_id", "ts", "tipo"] + COLS)


def _same(a, b) -> bool:
    for c in COLS:
        x, y = a.get(c), b.get(c)
        if (pd.isna(x) and pd.isna(y)) or (pd.notna(x) and pd.notna(y) and float(x) == float(y)):
            continue
        return False
    return True


def snapshot(rows: pd.DataFrame, ts: str | None = None, path=PATH) -> int:
    """Agrega una foto de las líneas de `rows` (game_id + COLS). Devuelve cuántas filas agregó."""
    hist = _load(path)
    ts = ts or now_utc()
    last = hist[hist.tipo == "foto"].sort_values("ts").groupby("game_id").tail(1).set_index("game_id")
    new = []
    for r in rows.itertuples(index=False):
        d = r._asdict()
        if d["game_id"] in last.index and _same(last.loc[d["game_id"]].to_dict(), d):
            continue
        if not hist[(hist.game_id == d["game_id"]) & (hist.ts == ts)].empty:
            continue
        new.append({"game_id": d["game_id"], "ts": ts, "tipo": "foto", **{c: d.get(c) for c in COLS}})
    if new:
        hist = pd.concat([hist, pd.DataFrame(new)], ignore_index=True)
        hist.sort_values(["game_id", "ts"]).to_csv(path, index=False)
    return len(new)


def kickoff_utc(gameday, gametime) -> str:
    try:
        t = pd.Timestamp(f"{pd.Timestamp(gameday).date()} {gametime}").tz_localize("America/New_York").tz_convert("UTC")
        return t.strftime("%Y-%m-%dT%H:%MZ")
    except Exception:
        return pd.Timestamp(gameday).strftime("%Y-%m-%dT17:00Z")


def add_closings(games: pd.DataFrame, path=PATH) -> int:
    """Para partidos jugados que tienen historial, agrega la línea de cierre (una vez)."""
    hist = _load(path)
    if hist.empty:
        return 0
    have = set(hist.game_id)
    done = set(hist[hist.tipo == "cierre"].game_id)
    g = games[games.home_score.notna() & games.game_id.isin(have) & ~games.game_id.isin(done)]
    new = [{"game_id": r.game_id, "ts": kickoff_utc(r.gameday, r.gametime), "tipo": "cierre", **{c: getattr(r, c) for c in COLS}}
           for r in g.itertuples()]
    if new:
        hist = pd.concat([hist, pd.DataFrame(new)], ignore_index=True)
        hist.sort_values(["game_id", "ts"]).to_csv(path, index=False)
    return len(new)


def for_page(game_ids, path=PATH) -> dict:
    hist = _load(path)
    hist = hist[hist.game_id.isin(set(game_ids))].sort_values("ts")
    out = {}
    for gid, h in hist.groupby("game_id"):
        out[gid] = [{"ts": r.ts, "tipo": r.tipo,
                     **{k: (None if pd.isna(getattr(r, k)) else float(getattr(r, k))) for k in COLS}}
                    for r in h.itertuples()]
    return out
