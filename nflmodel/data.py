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
    return apply_qb_override(auto_qb_lesiones(g))


def auto_qb_lesiones(g: pd.DataFrame, lesiones: str = "data/lesiones.csv",
                     roster: str = "data/roster_semanal_2026.csv", qbg: str = "data/qb_games.csv",
                     estados=("Out",)) -> pd.DataFrame:
    """Si el QB titular previsto aparece 'Out' en el reporte oficial de lesiones de esa semana,
    lo cambia por el siguiente QB activo del equipo (el de más dropbacks recientes con el equipo).
    Solo partidos sin jugar de la semana que cubre el reporte. config/qb_override.json manda sobre esto."""
    if not all(os.path.exists(p) for p in (lesiones, roster)):
        return g
    inj = pd.read_csv(lesiones, low_memory=False)
    ros = pd.read_csv(roster, low_memory=False)
    if inj.empty or ros.empty:
        return g
    yr = int(inj.season.max()); wk = int(inj[inj.season == yr].week.max())
    inj = inj[(inj.season == yr) & (inj.week == wk)]
    fuera = set(inj.loc[inj.report_status.isin(estados), "gsis_id"].dropna())
    if not fuera:
        return g
    ros = ros[ros.season == yr]
    ros = ros[(ros.week == ros.week.max()) & (ros.position == "QB") & (ros.status == "ACT")]
    q = pd.read_csv(qbg) if os.path.exists(qbg) else pd.DataFrame(columns=["game_id", "team", "qb_id", "db"])
    q = q.assign(season=q.game_id.str[:4].astype(int))
    g = g.copy()
    m_wk = g.home_score.isna() & (g.season == yr) & (g.week == wk)
    for i in g.index[m_wk]:
        for side in ("home", "away"):
            team, qid = g.at[i, f"{side}_team"], g.at[i, f"{side}_qb_id"]
            if qid not in fuera:
                continue
            cand = ros[(ros.team == team) & (ros.gsis_id != qid) & ~ros.gsis_id.isin(fuera)]
            if cand.empty:
                continue
            qt = q[q.team == team]
            score = {c: (qt[(qt.qb_id == c) & (qt.season == yr)].db.sum(), qt[qt.qb_id == c].db.sum(),
                         q[q.qb_id == c].db.sum()) for c in cand.gsis_id}
            nuevo = max(score, key=score.get)
            nombre = cand.loc[cand.gsis_id == nuevo, "full_name"].iloc[0]
            print(f"QB automático: {team} {g.at[i, side + '_qb_name']} (Out, semana {wk}) -> {nombre}")
            g.at[i, f"{side}_qb_id"] = nuevo
            g.at[i, f"{side}_qb_name"] = nombre
    return g


def avisa_qb(g: pd.DataFrame, qbg: str = "data/qb_games.csv") -> list:
    """Equipos cuyo QB previsto para su próximo partido no es el que más jugó en el último: revisar a mano.
    (nflverse tarda en cambiar al titular cuando alguien regresa de lesión; pasó con Miami en la semana 16)."""
    if not os.path.exists(qbg):
        return []
    q = pd.read_csv(qbg).sort_values("db").groupby(["game_id", "team"]).tail(1).set_index(["game_id", "team"]).qb_id
    yr, out = int(g[g.home_score.notna()].season.max()), []
    x = g[g.season == yr].sort_values("gameday")
    for t in sorted(set(x.home_team)):
        y = x[(x.home_team == t) | (x.away_team == t)]
        ult, sig = y[y.home_score.notna()].tail(1), y[y.home_score.isna()].head(1)
        if ult.empty or sig.empty:
            continue
        s, u = sig.iloc[0], q.get((ult.iloc[0].game_id, t))
        lado = "home" if s.home_team == t else "away"
        if isinstance(u, str) and isinstance(s[f"{lado}_qb_id"], str) and u != s[f"{lado}_qb_id"]:
            out.append(f"{t}: previsto {s[lado + '_qb_name']}, el último partido lo jugó otro QB ({u})")
    return out


def qb_por_confirmar(g: pd.DataFrame) -> set:
    return {x.split(":")[0] for x in avisa_qb(g)}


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


def build_team_sit(pbp_dir: str, years) -> pd.DataFrame:
    """Datos de situación por equipo-partido (ataque): jugadas, yardas, primeros downs, 3a oportunidad,
    zona roja (series que llegan a la 20 rival y cuántas terminan en TD), sacks recibidos y balones perdidos.
    La defensa de un equipo es el ataque de su rival en ese partido."""
    out = []
    for y in years:
        f = os.path.join(pbp_dir, f"play_by_play_{y}.csv.gz")
        if not os.path.exists(f):
            continue
        cols = ["game_id", "posteam", "defteam", "play_type", "yards_gained", "down", "third_down_converted",
                "first_down_rush", "first_down_pass", "first_down_penalty", "sack", "interception", "fumble_lost",
                "yardline_100", "fixed_drive", "fixed_drive_result", "qb_kneel", "qb_spike", "two_point_attempt"]
        d = pd.read_csv(f, usecols=cols, low_memory=False)
        d = d[d.posteam.notna() & d.defteam.notna()]
        jug = d[d.play_type.isin(["pass", "run"]) & (d.two_point_attempt != 1) & (d.qb_kneel != 1) & (d.qb_spike != 1)]
        g = jug.groupby(["game_id", "posteam", "defteam"])
        a = pd.DataFrame({"jugadas": g.size(), "yardas": g.yards_gained.sum(),
                          "ter_int": g.apply(lambda x: (x.down == 3).sum()),
                          "ter_conv": g.apply(lambda x: ((x.down == 3) & (x.third_down_converted == 1)).sum())})
        k = d.groupby(["game_id", "posteam", "defteam"])
        a["primeros"] = k.first_down_rush.sum() + k.first_down_pass.sum() + k.first_down_penalty.sum()
        a["sacks"] = k.sack.sum()
        a["perdidas"] = k.interception.sum() + k.fumble_lost.sum()
        rz = d[d.yardline_100 <= 20].groupby(["game_id", "posteam", "defteam", "fixed_drive"]).fixed_drive_result.first().reset_index()
        rz["td"] = rz.fixed_drive_result == "Touchdown"
        r = rz.groupby(["game_id", "posteam", "defteam"]).agg(zr_series=("td", "size"), zr_td=("td", "sum"))
        a = a.join(r, how="left").fillna({"zr_series": 0, "zr_td": 0}).reset_index().rename(columns={"posteam": "team", "defteam": "opp"})
        out.append(a)
        print(f"  situación {y}: {len(a)} equipo-partidos")
    cols_int = ["jugadas", "ter_int", "ter_conv", "primeros", "sacks", "perdidas", "zr_series", "zr_td"]
    res = pd.concat(out, ignore_index=True) if out else pd.DataFrame()
    for c in cols_int:
        if c in res:
            res[c] = res[c].astype(int)
    return res
