"""Actualización completa en este entorno (equivalente a predict.py --actualizar).

Descarga datos frescos de nflverse para la temporada en curso, reconstruye los cachés
y las features. Después hay que correr generar_pagina.py.
"""
import os
import shutil
import subprocess
import sys
import warnings

warnings.filterwarnings("ignore")
sys.path.insert(0, ".")
import pandas as pd

from nflmodel.data import build_qb_games, build_team_epa, load_games, build_team_sit
from nflmodel.features import build_features
from nflmodel.props import build_extras, load_player_weeks, load_trimmed, save_trimmed

YR = int(sys.argv[1]) if len(sys.argv) > 1 else 2026
REL = "https://github.com/nflverse/nflverse-data/releases/download"


def sh(cmd):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    if r.returncode:
        print("ERROR:", cmd, r.stderr[-300:])
    return r


# 1) descargas
sh("curl -sSL --max-time 120 -o data/games.csv https://raw.githubusercontent.com/nflverse/nfldata/master/data/games.csv")
sh(f"curl -sSL --max-time 120 -o data/roster_semanal_{YR}.csv {REL}/weekly_rosters/roster_weekly_{YR}.csv")
sh(f"curl -sSL --max-time 60 -o data/teams_logos.csv {REL}/teams/teams_colors_logos.csv")
sh(f"curl -sSL --max-time 300 -o ../raw_pbp/play_by_play_{YR}.csv.gz {REL}/pbp/play_by_play_{YR}.csv.gz")
for name, url in ((f"stats_player_week_{YR}.csv", f"{REL}/stats_player/stats_player_week_{YR}.csv"),
                  (f"snap_counts_{YR}.csv", f"{REL}/snap_counts/snap_counts_{YR}.csv"),
                  (f"injuries_{YR}.csv", f"{REL}/injuries/injuries_{YR}.csv")):
    sh(f"curl -sSL --max-time 300 -o ../raw_players/{name} {url}")


def merge(fn, new):
    if os.path.exists(fn):
        old = pd.read_csv(fn)
        new = pd.concat([old[~old.game_id.str.startswith(f"{YR}_")], new], ignore_index=True)
    new.to_csv(fn, index=False)


# 2) cachés de la temporada
merge("data/team_epa.csv", build_team_epa("../raw_pbp", years=[YR]))
merge("data/qb_games.csv", build_qb_games("../raw_pbp", years=[YR]))
merge("data/team_sit.csv", build_team_sit("../raw_pbp", years=[YR]))
os.makedirs("/tmp/jug", exist_ok=True)
shutil.copy(f"../raw_players/stats_player_week_{YR}.csv", "/tmp/jug/")
nuevo = load_player_weeks("/tmp/jug")
viejo = load_trimmed("data/jugadores.csv")
save_trimmed(pd.concat([viejo[viejo.season != YR], nuevo]), "data/jugadores.csv")
shutil.copy(f"../raw_players/injuries_{YR}.csv", "data/lesiones.csv")
ex, pr = build_extras("../raw_pbp", "../raw_players", "data/players.csv", [YR])
merge("data/jugadores_extra.csv", ex)
merge("data/equipo_proe.csv", pr)

from nflmodel.lesiones import guarda_uso
guarda_uso([f"../raw_players/snap_counts_{YR}.csv"])

# 3) features
g = load_games("data/games.csv")
L = build_features(g, pd.read_csv("data/team_epa.csv"), pd.read_csv("data/qb_games.csv"))
L.to_pickle("data/long.pkl")
jug = g[(g.season == YR) & g.home_score.notna()]
print(f"Listo: {len(jug)} partidos {YR} jugados; última semana completa: {int(jug.week.max())}")
pbp_w = pd.read_csv(f"../raw_pbp/play_by_play_{YR}.csv.gz", usecols=["week"]).week.max()
st_w = pd.read_csv(f"../raw_players/stats_player_week_{YR}.csv", usecols=["week"]).week.max()
inj_w = pd.read_csv(f"../raw_players/injuries_{YR}.csv", usecols=["week"]).week.max()
print(f"Semana más reciente — play-by-play: {pbp_w}, stats de jugadores: {st_w}, lesiones: {inj_w}")
