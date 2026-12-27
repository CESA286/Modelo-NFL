"""Probabilidad de ganar según Polymarket (datos públicos, sin clave ni costo).

Solo es informativo: no entra al modelo ni a las apuestas con valor. En 102 partidos de 2026 acertó
igual que las casas y que el modelo, y apostar cuando difiere del modelo no dio ventaja.
"""
from __future__ import annotations

import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

GAMMA = "https://gamma-api.polymarket.com/events?slug="
HIST = "https://data-api.polymarket.com/v2/prices-history"
CADA = 4 * 3600      # un punto cada 4 horas
ALIAS = {"LA": ["la", "lar"], "WAS": ["was", "wsh"], "JAX": ["jax", "jac"], "ARI": ["ari", "az"]}


def _get(url: str, intentos: int = 3):
    for i in range(intentos):
        try:
            r = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            return json.load(urllib.request.urlopen(r, timeout=20))
        except Exception:
            if i == intentos - 1:
                return None
            time.sleep(1 + i)


def inicio(gameday, gametime) -> pd.Timestamp:
    """Hora de inicio en UTC (nflverse la da en hora del Este)."""
    return pd.Timestamp(f"{pd.Timestamp(gameday):%Y-%m-%d} {str(gametime)[:5]}", tz="America/New_York").tz_convert("UTC")


def _serie(tok: str, ini: int, fin: int, cada: int) -> dict:
    H = _get(f"{HIST}?token_id={tok}&start={ini}&end={fin}&bucketSeconds={cada}")
    return {int(z["timestamp"]): round(100 * float(z["price"]), 1) for z in (H or {}).get("data", [])}


def _historia(tok: str, ini: int, fin: int, corte: int) -> list:
    """Puntos cada ~4 horas. El resumen por hora de Polymarket llega con días de atraso, así que los
    huecos se completan con la serie fina (5 minutos)."""
    d = _serie(tok, ini, fin, CADA)
    ts = sorted(t for t in d if t <= fin)
    bordes = ts + [fin] if ts else [ini, fin]
    for x, y in zip(bordes, bordes[1:]):
        if y - x > 2 * CADA:
            for z in range(x, y, 86400):      # la serie fina se pide por tramos de un día
                d.update(_serie(tok, z, min(z + 86400, y), 300))
    out, ult = [], 0
    puntos = sorted((t, v) for t, v in d.items() if t <= corte)
    for i, (t, v) in enumerate(puntos):
        if t - ult >= CADA - 600 or i == len(puntos) - 1:
            out.append([t, v])
            ult = t
    return out


def _linea(mk: list, tipo: str, linea, minimo: float = 5000) -> dict | None:
    """Mercado de spread o total más cercano a la línea de la casa (a 1 punto o menos; si empatan, el de más dinero).
    `p` = prob. de que cubra el LOCAL (spread) o de Over (total); `linea` en el formato de la página (> 0 = local favorito).
    Con menos de `minimo` dólares el precio no es confiable y solo se devuelve el volumen."""
    if linea is None or linea != linea:
        return None
    op = []
    for m in mk:
        if m.get("sportsMarketType") != tipo or m.get("closed") or m.get("line") is None:
            continue
        try:
            p, x, v = float(json.loads(m["outcomePrices"])[0]), float(m["line"]), float(m.get("volume") or 0)
        except Exception:
            continue
        if tipo == "spreads":           # la primera opción es el equipo del nombre, con su hándicap en `line`
            if "-spread-home-" in m["slug"]:
                x = -x
            elif "-spread-away-" in m["slug"]:
                p = 1 - p
            else:
                continue
        if abs(x - linea) <= 1 and 0 < p < 1:
            op.append((v < minimo, abs(x - linea), -v, {"slug": m["slug"], "linea": x, "p": round(p, 4), "vol": round(v)}))
    if not op:
        return None
    b = min(op, key=lambda z: z[:3])
    return {"vol": b[3]["vol"]} if b[0] else b[3]


def _uno(r) -> tuple[str, dict | None]:
    try:
        ko = inicio(r.gameday, r.gametime)
    except Exception:
        return r.game_id, None
    # el nombre del evento lleva la fecha en UTC; a veces cambia un día si movieron el partido
    dias = dict.fromkeys(f"{ko + pd.Timedelta(days=d):%Y-%m-%d}" for d in (0, -1, 1))
    for f in dias:
        for a in ALIAS.get(r.away_team, [r.away_team.lower()]):
            for h in ALIAS.get(r.home_team, [r.home_team.lower()]):
                slug = f"nfl-{a}-{h}-{f}"
                ev = _get(GAMMA + slug)
                if not ev:
                    continue
                m = next((x for x in ev[0].get("markets", []) if x.get("slug") == slug), None)
                if not m:
                    continue
                try:
                    tok = json.loads(m["clobTokenIds"])[1]       # [visita, local]
                    p = float(json.loads(m["outcomePrices"])[1])
                except Exception:
                    return r.game_id, None
                ahora = int(time.time())
                k = int(ko.timestamp())
                fin = min(ahora, k)
                corte = fin - (3600 if ahora >= k else 0)
                pts = _historia(tok, fin - 7 * 86400, fin, corte)
                if ahora >= k:                     # ya empezó: se queda el último precio de antes del inicio
                    if not pts:
                        return r.game_id, None
                    p = pts[-1][1] / 100
                elif not pts or pts[-1][1] != round(100 * p, 1) or ahora - pts[-1][0] > 1800:
                    pts.append([ahora, round(100 * p, 1)])
                if not 0 < p < 1:
                    return r.game_id, None
                out = {"slug": slug, "p": round(p, 4), "h": pts, "vol": round(float(m.get("volume") or 0)), "ts": ahora}
                if ahora < k:      # al empezar, esos precios ya son en vivo
                    for c, tipo, ln in (("sp", "spreads", r.spread_line), ("tot", "totals", r.total_line)):
                        x = _linea(ev[0]["markets"], tipo, ln)
                        if x:
                            out[c] = x
                return r.game_id, out
    return r.game_id, None


def para_pagina(games: pd.DataFrame, game_ids) -> dict:
    """{game_id: {p: prob. del LOCAL, h: [[segundo, % local], ...], vol, slug, ts, sp y tot: {slug, linea, p, vol}}}"""
    g = games[games.game_id.isin(set(game_ids))]
    with ThreadPoolExecutor(6) as ex:
        return {i: d for i, d in ex.map(_uno, g.itertuples(index=False)) if d}
