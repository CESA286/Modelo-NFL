"""Predicciones para los próximos partidos.

Ejemplos:
  python predict.py --actualizar                 # baja datos frescos y predice la próxima semana
  python predict.py --temporada 2026 --semana 10
  python predict.py --lineas mis_lineas.csv      # usa las líneas/momios de TU casa de apuestas

Formato de mis_lineas.csv (todas las columnas excepto game_id son opcionales):
  game_id,spread_line,total_line,home_moneyline,away_moneyline,home_spread_odds,away_spread_odds,
  over_odds,under_odds,home_tt_line,away_tt_line,home_tt_over_odds,home_tt_under_odds,
  away_tt_over_odds,away_tt_under_odds
  (spread_line > 0 = el LOCAL es favorito por esos puntos; p.ej. KC -7 en casa -> 7)
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd

from backtest import LINE_COLS, get_long
from nflmodel.betting import bet_candidates, prob_to_american
from nflmodel.data import GAMES_URL, build_qb_games, build_team_epa, download_pbp, load_games
from nflmodel.features import build_features
from nflmodel.model import NFLModel

PBP_DIR = "data/pbp"


def actualizar():
    import urllib.request

    print("Descargando games.csv ...")
    urllib.request.urlretrieve(GAMES_URL, "data/games.csv")
    yr = int(load_games("data/games.csv").query("home_score.notna()").season.max())
    download_pbp([yr], PBP_DIR)
    # recalcula solo la temporada en curso y la une al histórico
    new = build_team_epa(PBP_DIR, years=[yr])
    if os.path.exists("data/team_epa.csv"):
        old = pd.read_csv("data/team_epa.csv")
        old = old[~old.game_id.str.startswith(f"{yr}_")]
        new = pd.concat([old, new], ignore_index=True)
    new.to_csv("data/team_epa.csv", index=False)
    q = build_qb_games(PBP_DIR, years=[yr])
    if os.path.exists("data/qb_games.csv"):
        old = pd.read_csv("data/qb_games.csv")
        q = pd.concat([old[~old.game_id.str.startswith(f"{yr}_")], q], ignore_index=True)
    q.to_csv("data/qb_games.csv", index=False)
    # props: estadísticas por jugador de la temporada en curso + reporte de lesiones
    from nflmodel.props import INJ_URL, STATS_URL, load_player_weeks, load_trimmed, save_trimmed
    tmp = "data/_jug"
    os.makedirs(tmp, exist_ok=True)
    urllib.request.urlretrieve(STATS_URL.format(year=yr), f"{tmp}/stats_player_week_{yr}.csv")
    urllib.request.urlretrieve(INJ_URL.format(year=yr), "data/lesiones.csv")
    nuevo = load_player_weeks(tmp)
    if os.path.exists("data/jugadores.csv"):
        viejo = load_trimmed("data/jugadores.csv")
        nuevo = pd.concat([viejo[viejo.season != yr], nuevo], ignore_index=True)
    save_trimmed(nuevo, "data/jugadores.csv")
    # snaps, zona roja y PROE de la temporada en curso
    from nflmodel.props import PLAYERS_URL, SNAP_URL, build_extras
    urllib.request.urlretrieve(SNAP_URL.format(year=yr), f"{tmp}/snap_counts_{yr}.csv")
    if not os.path.exists("data/players.csv"):
        urllib.request.urlretrieve(PLAYERS_URL, "data/players.csv")
    ex, pr = build_extras(PBP_DIR, tmp, "data/players.csv", [yr])
    for fn, new in (("data/jugadores_extra.csv", ex), ("data/equipo_proe.csv", pr)):
        if os.path.exists(fn):
            old = pd.read_csv(fn)
            new = pd.concat([old[~old.game_id.str.startswith(f"{yr}_")], new], ignore_index=True)
        new.to_csv(fn, index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--temporada", type=int)
    ap.add_argument("--semana", type=int)
    ap.add_argument("--lineas", help="CSV con tus líneas/momios")
    ap.add_argument("--min-ev", type=float, default=0.03)
    ap.add_argument("--modo", choices=["mercado", "modelo"], default="mercado")
    ap.add_argument("--peso-spread", type=float, default=0.15)
    ap.add_argument("--peso-total", type=float, default=0.10)
    ap.add_argument("--bankroll", type=float, default=1000.0)
    ap.add_argument("--actualizar", action="store_true", help="descarga datos nuevos de nflverse")
    a = ap.parse_args()

    if a.actualizar:
        actualizar()
    games = load_games("data/games.csv")
    if a.actualizar or not os.path.exists("data/long.pkl"):
        e = build_team_epa(PBP_DIR, cache="data/team_epa.csv")
        q = build_qb_games(PBP_DIR, cache="data/qb_games.csv")
        long = build_features(games, e, q)
        long.to_pickle("data/long.pkl")
    else:
        long = get_long()

    pending = games[games["home_score"].isna()]
    if a.temporada is None or a.semana is None:
        nxt = pending.sort_values("gameday").iloc[0]
        a.temporada, a.semana = int(nxt.season), int(nxt.week)
    target = long[(long.season == a.temporada) & (long.week == a.semana) & long.points.isna()]
    if target.empty:
        raise SystemExit("No hay partidos pendientes para esa semana.")

    lines = games[LINE_COLS].copy()
    if a.lineas:
        mine = pd.read_csv(a.lineas)
        lines = lines.set_index("game_id")
        mine = mine.set_index("game_id")
        for c in mine.columns:
            lines.loc[mine.index.intersection(lines.index), c] = mine[c]
        lines = lines.reset_index()

    train = long[(long.season >= 2007) & long.points.notna()]
    m = NFLModel(mode=a.modo, peso_spread=a.peso_spread, peso_total=a.peso_total,
                 peso_tt=a.peso_total).fit(train, games[LINE_COLS])
    tbl = m.game_table(target, lines)

    print(f"\n=== Temporada {a.temporada}, semana {a.semana} — modo '{a.modo}' "
          f"(entrenado con {m.n_train_} partidos) ===\n")
    rows = []
    for _, r in tbl.sort_values("gameday").iterrows():
        h, v = r.home_team, r.away_team
        fav, pfav = (h, r.p_home_win) if r.p_home_win >= 0.5 else (v, 1 - r.p_home_win)
        sl = r.spread_line
        fm = r.get("final_margin", r.pred_margin)
        ft = r.get("final_total", r.pred_total)
        fh = r.get("final_home_pts", r.pred_home_pts)
        fa = r.get("final_away_pts", r.pred_away_pts)
        rows.append({
            "partido": f"{v} @ {h}",
            "fecha": r.gameday.strftime("%a %d-%b"),
            "proy_modelo": f"{v} {r.pred_away_pts:.1f} - {h} {r.pred_home_pts:.1f}",
            "ganador": f"{fav} {pfav:.0%} (justo {prob_to_american(pfav):+.0f})",
            "spread_mercado": f"{h} {-sl:+.1f}" if pd.notna(sl) else "-",
            "spread_modelo": f"{h} {-r.pred_margin:+.1f}",
            "p_cover_local": f"{r.get('p_home_cover', np.nan):.1%}",
            "total_mercado": r.total_line,
            "total_modelo": round(r.pred_total, 1),
            "p_over": f"{r.get('p_over', np.nan):.1%}",
            "tt_local": f"{r.get('home_tt_line', np.nan)} (P over {r.get('p_home_tt_over', np.nan):.0%})",
            "tt_visita": f"{r.get('away_tt_line', np.nan)} (P over {r.get('p_away_tt_over', np.nan):.0%})",
            "final_margen": round(fm, 1), "final_total": round(ft, 1),
            "final_pts_local": round(fh, 1), "final_pts_visita": round(fa, 1),
        })
    out = pd.DataFrame(rows)
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(out.drop(columns=["final_margen", "final_total", "final_pts_local", "final_pts_visita"]).to_string(index=False))

    B = bet_candidates(tbl, min_ev=a.min_ev)
    val = B[B.value].copy()
    val["apuesta_$"] = (val.stake * a.bankroll).round(2)
    print(f"\n--- Apuestas con EV >= {a.min_ev:.0%} (1/4 Kelly, bankroll {a.bankroll:.0f}) ---")
    if val.empty:
        print("Ninguna. El modelo no ve valor suficiente contra estas líneas.")
    else:
        show = val[["matchup", "market", "pick", "line", "odds", "p_win", "p_push", "ev", "apuesta_$"]]
        print(show.round(3).to_string(index=False))
    os.makedirs("salidas", exist_ok=True)
    tag = f"{a.temporada}_s{a.semana:02d}"
    tbl.to_csv(f"salidas/predicciones_{tag}.csv", index=False)
    B.to_csv(f"salidas/apuestas_{tag}.csv", index=False)
    print(f"\nGuardado en salidas/predicciones_{tag}.csv y salidas/apuestas_{tag}.csv")


if __name__ == "__main__":
    main()
