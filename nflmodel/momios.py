"""Momios por casa de apuestas vía The Odds API (https://the-odds-api.com).

La clave va en config/odds_api.json: {"odds_api_key": "..."}  (nunca en la página publicada).
Cada descarga cuesta 3 créditos (3 mercados × 1 grupo de hasta 10 casas).

Convención de salida igual que nflverse: spread_line > 0 = el LOCAL es favorito por esos puntos.
"""
from __future__ import annotations

import json
import os
import urllib.request

import pandas as pd

from .data import norm_team

BOOKS = ["fanduel", "betmgm", "draftkings", "pinnacle", "hardrockbet", "betonlineag",
         "lowvig", "betway"]          # máx. 10 = 1 grupo (betway es de la región UK de la API)
NOMBRES = {"fanduel": "FanDuel", "betmgm": "BetMGM", "draftkings": "DraftKings", "pinnacle": "Pinnacle",
           "hardrockbet": "Hard Rock", "betonlineag": "BetOnline", "lowvig": "LowVig", "betway": "Betway"}
CFG = "config/odds_api.json"
ACTUAL = "data/momios_actuales.csv"
HIST = "data/momios_historial.csv"
COLS = ["spread_line", "home_spread_odds", "away_spread_odds", "total_line", "over_odds", "under_odds",
        "home_moneyline", "away_moneyline", "home_tt_line", "home_tt_over_odds", "home_tt_under_odds",
        "away_tt_line", "away_tt_over_odds", "away_tt_under_odds"]


def api_key(path=CFG):
    if os.environ.get("ODDS_API_KEY"):
        return os.environ["ODDS_API_KEY"]
    if os.path.exists(path):
        return json.load(open(path)).get("odds_api_key")
    return None


def fetch(key: str) -> tuple[list, dict]:
    url = ("https://api.the-odds-api.com/v4/sports/americanfootball_nfl/odds/"
           f"?apiKey={key}&bookmakers={','.join(BOOKS)}&markets=h2h,spreads,totals&oddsFormat=american")
    r = urllib.request.urlopen(url, timeout=60)
    info = {"restantes": r.headers.get("x-requests-remaining"), "usados": r.headers.get("x-requests-used"),
            "costo": r.headers.get("x-requests-last")}
    return json.load(r), info


def _team_map(teams_csv="data/teams.csv"):
    t = pd.read_csv(teams_csv)
    t = t[t.season == t.season.max()]
    return {r.full: norm_team(pd.Series([r.team]))[0] for r in t.itertuples()}


def parse(events: list, games: pd.DataFrame, ts: str) -> pd.DataFrame:
    """Una fila por partido y casa, con el game_id de nflverse."""
    tm = _team_map()
    pend = games[games.home_score.isna()].copy()
    pend["d"] = pd.to_datetime(pend.gameday).dt.date
    rows = []
    for e in events:
        h, a = tm.get(e["home_team"]), tm.get(e["away_team"])
        if not h or not a:
            continue
        day = pd.Timestamp(e["commence_time"]).tz_convert("America/New_York").date()
        m = pend[(pend.home_team == h) & (pend.away_team == a)]
        if m.empty:
            continue
        m = m.iloc[(pd.Series([abs((x - day).days) for x in m.d])).argsort().iloc[:1]]
        gid = m.game_id.iloc[0]
        for b in e["bookmakers"]:
            r = {"game_id": gid, "book": b["key"], "ts": ts, "actualizado": b.get("last_update")}
            for mk in b["markets"]:
                o = {x["name"]: x for x in mk["outcomes"]}
                if mk["key"] == "h2h":
                    r["home_moneyline"] = o.get(e["home_team"], {}).get("price")
                    r["away_moneyline"] = o.get(e["away_team"], {}).get("price")
                elif mk["key"] == "spreads":
                    hp = o.get(e["home_team"], {})
                    if "point" in hp:
                        r["spread_line"] = -float(hp["point"])
                        r["home_spread_odds"] = hp.get("price")
                        r["away_spread_odds"] = o.get(e["away_team"], {}).get("price")
                elif mk["key"] == "totals":
                    ov, un = o.get("Over", {}), o.get("Under", {})
                    if "point" in ov:
                        r["total_line"] = float(ov["point"])
                        r["over_odds"], r["under_odds"] = ov.get("price"), un.get("price")
            rows.append(r)
    return pd.DataFrame(rows)


def empezo(e: dict) -> bool:
    """True si el partido ya empezó: la API manda momios EN VIVO, que no sirven para comparar con el modelo."""
    return pd.Timestamp(e["commence_time"]) <= pd.Timestamp.now("UTC")


def update(games: pd.DataFrame, ts: str) -> dict | None:
    """Descarga, guarda actuales + historial. Devuelve info de créditos (o None sin clave)."""
    key = api_key()
    if not key:
        return None
    ev, info = fetch(key)
    vivos = [e for e in ev if empezo(e)]
    df = parse([e for e in ev if not empezo(e)], games, ts)
    if df.empty:
        return info
    act = df
    if vivos and os.path.exists(ACTUAL):   # los que ya empezaron conservan sus últimos momios de antes del inicio
        gv = parse(vivos, games, ts)
        old = pd.read_csv(ACTUAL)
        old = old[old.game_id.isin(set(gv.game_id) if len(gv) else set())]
        act = pd.concat([df, old], ignore_index=True)
    act.to_csv(ACTUAL, index=False)
    if os.path.exists(HIST):
        df = pd.concat([pd.read_csv(HIST), df], ignore_index=True)
    df.to_csv(HIST, index=False)
    info["partidos"] = int(df[df.ts == ts].game_id.nunique())
    return info


def for_page(game_ids) -> dict:
    """{game_id: {book: {...}}} con las líneas más recientes."""
    if not os.path.exists(ACTUAL):
        return {}
    df = pd.read_csv(ACTUAL)
    df = df[df.game_id.isin(set(game_ids)) & df.book.isin(BOOKS)]
    out = {}
    for r in df.itertuples(index=False):
        d = {c: (None if pd.isna(getattr(r, c, None)) else float(getattr(r, c))) if hasattr(r, c) else None for c in COLS}
        out.setdefault(r.game_id, {})[r.book] = d
    return out


def update_team_totals(games: pd.DataFrame, game_ids, book: str = "fanduel") -> dict | None:
    """Totales por equipo de FanDuel (mercado team_totals, por evento: 1 crédito por partido).
    Los escribe en las filas de `book` de momios_actuales.csv."""
    key = api_key()
    if not key or not os.path.exists(ACTUAL):
        return None
    base = "https://api.the-odds-api.com/v4/sports/americanfootball_nfl"
    evs = json.load(urllib.request.urlopen(f"{base}/events?apiKey={key}", timeout=60))  # gratis
    tm = _team_map()
    gm = games.set_index("game_id")
    want = set(game_ids)
    df = pd.read_csv(ACTUAL)
    for c in COLS:
        if c not in df:
            df[c] = None
    n, info = 0, {}
    for e in evs:
        h, a = tm.get(e["home_team"]), tm.get(e["away_team"])
        gid = next((g for g in want if g in gm.index and gm.loc[g, "home_team"] == h and gm.loc[g, "away_team"] == a), None)
        if gid is None or empezo(e):
            continue
        url = f"{base}/events/{e['id']}/odds?apiKey={key}&bookmakers={book}&markets=team_totals&oddsFormat=american"
        try:
            r = urllib.request.urlopen(url, timeout=60)
        except Exception:
            continue
        info = {"restantes": r.headers.get("x-requests-remaining")}
        d = json.load(r)
        vals = {}
        for b in d.get("bookmakers", []):
            for mk in b["markets"]:
                if mk["key"] != "team_totals":
                    continue
                for o in mk["outcomes"]:
                    side = "home" if o.get("description") == e["home_team"] else "away" if o.get("description") == e["away_team"] else None
                    if side is None or "point" not in o:
                        continue
                    vals[f"{side}_tt_line"] = float(o["point"])
                    vals[f"{side}_tt_{'over' if o['name'] == 'Over' else 'under'}_odds"] = o.get("price")
        if not vals:
            continue
        m = (df.game_id == gid) & (df.book == book)
        if not m.any():
            df = pd.concat([df, pd.DataFrame([{"game_id": gid, "book": book}])], ignore_index=True)
            m = (df.game_id == gid) & (df.book == book)
        for k, v in vals.items():
            df.loc[m, k] = v
        n += 1
    df.to_csv(ACTUAL, index=False)
    info["partidos"] = n
    return info


def historial(game_ids, games: pd.DataFrame) -> dict:
    """{game_id: {casa: [[segundo, spread_line, total_line], ...]}}: solo los cambios y la última consulta, antes del inicio."""
    from .registro import _inicio
    if not os.path.exists(HIST):
        return {}
    d = pd.read_csv(HIST)
    ko = {g["game_id"]: _inicio(pd.Series(g)) for g in games[games.game_id.isin(set(game_ids))].to_dict("records")}
    d = d[d.game_id.isin(ko) & d.spread_line.notna() & d.total_line.notna()]
    out = {}
    for (gid, b), x in d.sort_values("ts").groupby(["game_id", "book"]):
        P = [[int(pd.Timestamp(t).timestamp()), float(a), float(c)] for t, a, c in zip(x.ts, x.spread_line, x.total_line)
             if pd.Timestamp(t) < ko[gid]]
        K = [p for i, p in enumerate(P) if i in (0, len(P) - 1) or p[1:] != P[i - 1][1:]]
        if K:
            out.setdefault(gid, {})[b] = K
    return out
