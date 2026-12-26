"""Pronóstico del clima para cada partido (Open-Meteo, gratis y sin clave).

Backtest 2012-2025 (partidos al aire libre, contra la línea de cierre):
  - viento >= 10 mph  -> Under 56.6% (463-355, 818 partidos), rentable en 11 de 14 temporadas
  - viento >= 10 mph y lluvia -> Under 67.5% (52-25, 77 partidos)
  - lluvia sin viento -> 52.1% (sin ventaja); nieve -> tiende al Over (45.5% Under)
El clima NO cambia las probabilidades del partido (ganador, spread, total): solo se muestra y se marca la alerta.
Sí ajusta las props de pase y recepción (ver factor_clima en props.py).
"""
from __future__ import annotations

import json
import time
import urllib.request
from datetime import datetime, timedelta

import pandas as pd

# coordenadas del estadio del equipo local
ESTADIOS = {
    "ARI": (33.5276, -112.2626), "ATL": (33.7554, -84.4008), "BAL": (39.2780, -76.6227), "BUF": (42.7738, -78.7870),
    "CAR": (35.2258, -80.8528), "CHI": (41.8623, -87.6167), "CIN": (39.0954, -84.5160), "CLE": (41.5061, -81.6995),
    "DAL": (32.7473, -97.0945), "DEN": (39.7439, -105.0201), "DET": (42.3400, -83.0456), "GB": (44.5013, -88.0622),
    "HOU": (29.6847, -95.4107), "IND": (39.7601, -86.1639), "JAX": (30.3239, -81.6373), "KC": (39.0489, -94.4839),
    "LA": (33.9535, -118.3392), "LAC": (33.9535, -118.3392), "LV": (36.0909, -115.1833), "MIA": (25.9580, -80.2389),
    "MIN": (44.9738, -93.2581), "NE": (42.0909, -71.2643), "NO": (29.9511, -90.0812), "NYG": (40.8135, -74.0745),
    "NYJ": (40.8135, -74.0745), "PHI": (39.9008, -75.1675), "PIT": (40.4468, -80.0158), "SEA": (47.5952, -122.3316),
    "SF": (37.4030, -121.9700), "TB": (27.9759, -82.5033), "TEN": (36.1665, -86.7713), "WAS": (38.9076, -76.8645),
}
# domos y techos retráctiles (se cierran con mal clima): el clima no cuenta
TECHADOS = {"ARI", "ATL", "DAL", "DET", "HOU", "IND", "LA", "LAC", "LV", "MIN", "NO"}

VIENTO_MIN = 10.0      # mph (umbral del backtest)
LLUVIA_MM = 1.0        # mm acumulados en el partido
LLUVIA_PROB = 60       # % de probabilidad máxima


CACHE = "data/clima.json"   # último pronóstico bueno, por si el servicio rechaza la consulta
CACHE_HORAS = 36


def _get(url: str, intentos: int = 3) -> dict:
    for i in range(intentos):
        try:
            return json.load(urllib.request.urlopen(url, timeout=40))
        except Exception:
            if i == intentos - 1:
                raise
            time.sleep(2 * (i + 1))


def con_respaldo(out: dict, games: pd.DataFrame) -> dict:
    """Completa con el último pronóstico guardado (máx. 36 h) los partidos que no se pudieron consultar."""
    ahora = pd.Timestamp.now("UTC")
    try:
        old = json.load(open(CACHE))
    except Exception:
        old = {}
    pend = set(games[games.home_score.isna()].game_id)
    nuevo = {g: {"ts": ahora.isoformat(), "c": c} for g, c in out.items() if c and not c.get("techo")}
    for g, o in old.items():
        if g in pend and g not in out and ahora - pd.Timestamp(o["ts"]) <= pd.Timedelta(hours=CACHE_HORAS):
            out[g] = o["c"]
            nuevo[g] = o
    json.dump(nuevo, open(CACHE, "w"))
    return out


def pronosticos(games: pd.DataFrame, dias: int = 15) -> dict:
    """{game_id: {...}} para partidos pendientes dentro del alcance del pronóstico."""
    hoy = pd.Timestamp.now(tz="America/New_York").normalize().tz_localize(None)
    g = games.copy()
    g["gd"] = pd.to_datetime(g.gameday)
    g = g[g.home_score.isna() & (g.gd >= hoy) & (g.gd <= hoy + pd.Timedelta(days=dias))]
    out = {}
    for home, gg in g.groupby("home_team"):
        neutral = gg.location.eq("Neutral")
        for r in gg[neutral].itertuples():
            out[r.game_id] = None  # sede neutral: sin coordenadas fiables
        gg = gg[~neutral]
        if gg.empty:
            continue
        techo = home in TECHADOS or gg.roof.isin(["dome", "closed"]).all()
        if techo:
            for r in gg.itertuples():
                out[r.game_id] = {"techo": True}
            continue
        lat, lon = ESTADIOS[home]
        d0, d1 = gg.gd.min().strftime("%Y-%m-%d"), gg.gd.max().strftime("%Y-%m-%d")
        url = ("https://api.open-meteo.com/v1/forecast?"
               f"latitude={lat}&longitude={lon}&hourly=temperature_2m,precipitation_probability,precipitation,"
               "snowfall,wind_speed_10m,wind_gusts_10m&wind_speed_unit=mph&temperature_unit=fahrenheit"
               f"&timezone=America%2FNew_York&start_date={d0}&end_date={d1}")
        try:
            h = pd.DataFrame(_get(url)["hourly"])
        except Exception as ex:  # sin pronóstico no se marca nada
            print(f"Clima {home}: sin pronóstico ({ex})")
            continue
        h["time"] = pd.to_datetime(h.time)
        for r in gg.itertuples():
            k = datetime.strptime(f"{pd.Timestamp(r.gameday):%Y-%m-%d} {str(r.gametime)[:5]}", "%Y-%m-%d %H:%M").replace(minute=0)
            w = h[(h.time >= k) & (h.time <= k + timedelta(hours=3))]
            if w.empty or w.wind_speed_10m.isna().all():
                continue
            v = float(w.wind_speed_10m.mean())
            c = {
                "viento": round(v, 1),
                "rafagas": round(float(w.wind_gusts_10m.max()), 0),
                "prob_lluvia": int(w.precipitation_probability.max()) if w.precipitation_probability.notna().any() else None,
                "lluvia_mm": round(float(w.precipitation.sum()), 1),
                "nieve_cm": round(float(w.snowfall.sum()), 1),
                "temp": round(float(w.temperature_2m.mean()), 0),
            }
            mojado = c["lluvia_mm"] >= LLUVIA_MM or (c["prob_lluvia"] or 0) >= LLUVIA_PROB
            if c["nieve_cm"] >= 0.5:
                c["alerta"] = "nieve"
            elif v >= VIENTO_MIN and mojado:
                c["alerta"] = "fuerte"
            elif v >= VIENTO_MIN:
                c["alerta"] = "viento"
            out[r.game_id] = c
    return con_respaldo(out, games)
