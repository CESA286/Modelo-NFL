"""Descarga inicial completa (solo necesaria si quieres reconstruir el EPA histórico).

El paquete ya incluye data/games.csv y data/team_epa.csv, así que normalmente basta con
`python predict.py --actualizar`. Esto baja ~370 MB de play-by-play (2006-hoy).
"""
import os
import urllib.request

import pandas as pd

from nflmodel.data import GAMES_URL, build_qb_games, build_team_epa, download_pbp

os.makedirs("data", exist_ok=True)
urllib.request.urlretrieve(GAMES_URL, "data/games.csv")
download_pbp(range(2006, pd.Timestamp.today().year + 1), "data/pbp")
if os.path.exists("data/team_epa.csv"):
    os.remove("data/team_epa.csv")
build_team_epa("data/pbp", cache="data/team_epa.csv")
if os.path.exists("data/qb_games.csv"):
    os.remove("data/qb_games.csv")
build_qb_games("data/pbp", cache="data/qb_games.csv")
print("Listo.")
