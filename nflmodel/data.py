"""Carga de datos de nflverse: calendario/resultados/líneas y EPA por partido."""
from __future__ import annotations

import glob
import os

import numpy as np
import pandas as pd

GAMES_URL = "https://github.com/nflverse/nfldata/raw/master/data/games.csv"
PBP_URL = "https://github.com/nflverse/nflverse-data/releases/download/pbp/play_by_play_{year}.csv.gz"

# Unificamos franquicias que cambiaron de ciudad para que el rating sea continuo.
FRANCHISE = {"OAK": "LV", "SD": "LAC", "STL": "LA", "LAR": "LA"}


def norm_team(s: pd.Series) -> pd.Series:
    return s.replace(FRANCHISE)


def load_games(path: str | None = None) -> pd.DataFrame:
    """games.csv de nflverse. spread_line > 0 significa que el LOCAL es favorito."""
    g = pd.read_csv(path or GAMES_URL, low_memory=False)
    g["home_team"] = norm_team(g["home_team"])
    g["away_team"] = norm_team(g["away_team"])
    g["gameday"] = pd.to_datetime(g["gameday"])
    g["postseason"] = (g["game_type"] != "REG").astype(int)
    g = g.sort_values(["season", "week", "gameday", "game_id"]).reset_index(drop=True)
    return apply_qb_override(g)


def apply_qb_override(g: pd.DataFrame, path: str = "config/qb_override.json") -> pd.DataFrame:
    """Fuerza titulares (cambios de ultima hora que nflverse aun no refleja). Solo partidos sin jugar."""
    import json
    if not os.path.exists(path):
        return g
    ov = {k: v for k, v in json.load(open(path)).items() if not k.startswith("_")}
    pend = g["home_score"].isna()
    for team, (qid, name) in ov.items():
        for side in ("home", "away"):
            m = pend & (g[f"{side}_team"] == team)
            g.loc[m, f"{side}_qb_id"] = qid
            g.loc[m, f"{side}_qb_name"] = name
    return g


def build_team_epa(pbp_dir: str, cache: str | None = None, years=None) -> pd.DataFrame:
    """Agrega play-by-play a nivel equipo-partido (ofensiva).

    Excluye 'garbage time' (prob. de victoria fuera de 10%-90%).
    """
    if cache and os.path.exists(cache):
        return pd.read_csv(cache)
    cols = ["game_id", "posteam", "defteam", "epa", "success", "pass", "rush", "wp", "play_type"]
    files = sorted(glob.glob(os.path.join(pbp_dir, "play_by_play_*.csv.gz")))
    if years is not None:
        files = [f for f in files if int(f[-11:-7]) in set(years)]
    out = []
    for f in files:
        d = pd.read_csv(f, usecols=cols, low_memory=False)
        d = d[d["play_type"].isin(["pass", "run"]) & d["epa"].notna() & d["posteam"].notna()]
        d = d[(d["wp"] >= 0.10) & (d["wp"] <= 0.90)]
        d["pass_epa"] = np.where(d["pass"] == 1, d["epa"], np.nan)
        d["rush_epa"] = np.where(d["rush"] == 1, d["epa"], np.nan)
        agg = d.groupby(["game_id", "posteam"]).agg(
            off_epa=("epa", "mean"),
            off_sr=("success", "mean"),
            pass_epa=("pass_epa", "mean"),
            rush_epa=("rush_epa", "mean"),
            plays=("epa", "size"),
        ).reset_index()
        out.append(agg)
        print(f"  pbp {os.path.basename(f)}: {len(agg)} equipo-partidos")
    res = pd.concat(out, ignore_index=True).rename(columns={"posteam": "team"})
    res["team"] = norm_team(res["team"])
    if cache:
        os.makedirs(os.path.dirname(cache) or ".", exist_ok=True)
        res.to_csv(cache, index=False)
    return res


def download_pbp(years, dest: str) -> None:
    """Descarga los CSV de play-by-play (≈18 MB por temporada)."""
    import urllib.request

    os.makedirs(dest, exist_ok=True)
    for y in years:
        fn = os.path.join(dest, f"play_by_play_{y}.csv.gz")
        if not os.path.exists(fn) or y >= pd.Timestamp.today().year:
            print("descargando", y)
            urllib.request.urlretrieve(PBP_URL.format(year=y), fn)


def build_qb_games(pbp_dir: str, cache: str | None = None, years=None) -> pd.DataFrame:
    """EPA por dropback de cada QB en cada partido (pases, sacks y scrambles)."""
    if cache and os.path.exists(cache):
        return pd.read_csv(cache)
    cols = ["game_id", "posteam", "id", "qb_dropback", "qb_epa", "wp"]
    files = sorted(glob.glob(os.path.join(pbp_dir, "play_by_play_*.csv.gz")))
    if years is not None:
        files = [f for f in files if int(f[-11:-7]) in set(years)]
    out = []
    for f in files:
        d = pd.read_csv(f, usecols=cols, low_memory=False)
        d = d[(d["qb_dropback"] == 1) & d["qb_epa"].notna() & d["id"].notna()]
        d = d[(d["wp"] >= 0.05) & (d["wp"] <= 0.95)]
        agg = d.groupby(["game_id", "posteam", "id"]).agg(epa=("qb_epa", "sum"), db=("qb_epa", "size")).reset_index()
        out.append(agg)
    res = pd.concat(out, ignore_index=True).rename(columns={"posteam": "team", "id": "qb_id"})
    res["team"] = norm_team(res["team"])
    if cache:
        res.to_csv(cache, index=False)
    return res
