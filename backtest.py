"""Backtest walk-forward: para cada temporada S se entrena con 2007..S-1 y se predice S.

Uso:  python backtest.py --desde 2012 --hasta 2025 --min-ev 0.03
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd

from nflmodel.betting import bet_candidates, no_vig, settle
from nflmodel.data import build_qb_games, build_team_epa, load_games
from nflmodel.features import build_features
from nflmodel.model import NFLModel

LINE_COLS = ["game_id", "spread_line", "total_line", "home_moneyline", "away_moneyline",
             "home_spread_odds", "away_spread_odds", "over_odds", "under_odds"]


def get_long(games_path="data/games.csv", pbp_dir="data/pbp", cache="data/long.pkl", rebuild=False):
    if cache and os.path.exists(cache) and not rebuild:
        return pd.read_pickle(cache)
    g = load_games(games_path)
    e = build_team_epa(pbp_dir, cache="data/team_epa.csv")  # usa el caché si existe
    q = build_qb_games(pbp_dir, cache="data/qb_games.csv")
    L = build_features(g, e, q)
    L.to_pickle(cache)
    return L


def run(desde=2012, hasta=2025, min_ev=0.03, first_train=2007, alpha=10.0, verbose=True, sin_qb=False, **model_kw):
    from nflmodel.features import FEATURES
    if sin_qb:
        model_kw["features"] = list(FEATURES)
    games = load_games("data/games.csv")
    long = get_long()
    lines = games[LINE_COLS]
    tables, coefs = [], None
    for s in range(desde, hasta + 1):
        tr = long[(long["season"] >= first_train) & (long["season"] < s)]
        te = long[(long["season"] == s) & long["points"].notna()]
        m = NFLModel(alpha=alpha, **model_kw).fit(tr, lines)
        tables.append(m.game_table(te, lines).assign(bt_season=s))
        coefs = m.coefficients()
    T = pd.concat(tables, ignore_index=True)
    T["margin"] = T["home_score"] - T["away_score"]
    T["tot"] = T["home_score"] + T["away_score"]
    report(T, min_ev, verbose)
    if verbose:
        print("\nCoeficientes (estandarizados) del último modelo:\n", coefs.round(2).to_string())
    return T


def report(T: pd.DataFrame, min_ev: float, verbose=True):
    d = T.dropna(subset=["spread_line", "total_line"]).copy()
    played = d[d["margin"] != 0]
    hw = (played["margin"] > 0).astype(int)
    p = played["p_home_win"].clip(0.01, 0.99)
    print(f"\n=== BACKTEST {int(T.bt_season.min())}-{int(T.bt_season.max())}: {len(d)} partidos ===")
    print("\n-- Ganador --")
    print(f"Acierto modelo: {np.mean((p > 0.5) == hw):.3f} | favorito del mercado (spread): "
          f"{np.mean((played['spread_line'] > 0) == hw):.3f}")
    print(f"Log-loss modelo: {-np.mean(hw*np.log(p)+(1-hw)*np.log(1-p)):.4f} | Brier: {np.mean((p-hw)**2):.4f}")
    ml = played.dropna(subset=["home_moneyline", "away_moneyline"])
    if len(ml):
        pm = no_vig(ml["home_moneyline"], ml["away_moneyline"])
        hwm = (ml["margin"] > 0).astype(int)
        print(f"Log-loss mercado (moneyline sin vig, n={len(ml)}): "
              f"{-np.mean(hwm*np.log(pm)+(1-hwm)*np.log(1-pm)):.4f} | Brier: {np.mean((pm-hwm)**2):.4f} "
              f"| modelo en mismos partidos: {np.mean((ml['p_home_win']-hwm)**2):.4f}")
    print("\n-- Error absoluto medio (MAE) --")
    print(f"Margen: modelo {np.mean(abs(d.margin-d.pred_margin)):.2f} | línea de cierre {np.mean(abs(d.margin-d.spread_line)):.2f}")
    print(f"Total:  modelo {np.mean(abs(d.tot-d.pred_total)):.2f} | línea de cierre {np.mean(abs(d.tot-d.total_line)):.2f}")
    imp_h = (d.total_line + d.spread_line) / 2
    print(f"Puntos local: modelo {np.mean(abs(d.home_score-d.pred_home_pts)):.2f} | implícito mercado {np.mean(abs(d.home_score-imp_h)):.2f}")

    # Apuestas
    B = bet_candidates(d, min_ev=-1)
    res = d.set_index("game_id")
    def outcome(b):
        r = res.loc[b.game_id]
        if b.market == "moneyline":
            win = (r.margin > 0) if b.pick == r.home_team else (r.margin < 0)
            return win, r.margin == 0
        if b.market == "spread":
            x = r.margin if b.pick == r.home_team else -r.margin
            return x + b.line > 0, x + b.line == 0
        if b.market == "total":
            x = r.tot - b.line if b.pick == "Over" else b.line - r.tot
            return x > 0, x == 0
        team, side = b.pick.rsplit(" ", 1)
        pts = r.home_score if team == r.home_team else r.away_score
        x = pts - b.line if side == "Over" else b.line - pts
        return x > 0, x == 0
    oc = np.array([outcome(b) for b in B.itertuples()])
    B["won"], B["push"] = oc[:, 0], oc[:, 1]
    B["profit"] = settle(B["won"], B["push"], B["odds"])
    print(f"\n-- Apuestas con EV >= {min_ev:.0%} (1 unidad c/u; totales por equipo usan línea implícita a -110) --")
    print(f"{'mercado':<12}{'n':>6}{'ganadas%':>10}{'ROI':>9}   | ROI por umbral de EV: 0%  3%  6%  10%")
    for mk, grp in B.groupby("market"):
        sel = grp[grp.ev >= min_ev]
        dec = sel[~sel.push]
        thr = []
        for t in (0, .03, .06, .10):
            gg = grp[grp.ev >= t]
            thr.append(f"{gg.profit.mean():+.1%}({len(gg)})" if len(gg) else "  -  ")
        print(f"{mk:<12}{len(sel):>6}{dec.won.mean():>10.1%}{sel.profit.mean():>+9.1%}   | " + " ".join(thr))
    sel = B[B.ev >= min_ev]
    print(f"{'TODOS':<12}{len(sel):>6}{sel[~sel.push].won.mean():>10.1%}{sel.profit.mean():>+9.1%}")
    by = sel.merge(d[["game_id", "bt_season"]], on="game_id").groupby(["bt_season"]).profit.agg(["count", "mean", "sum"])
    if verbose:
        print("\nPor temporada (todas las apuestas con valor):\n", by.round(3).to_string())
    # Calibración del cover
    s = B[B.market == "spread"].copy()
    s["bin"] = pd.cut(s.p_win, [0, .45, .5, .53, .56, .6, 1])
    dec = s[~s.push]
    print("\nCalibración spread (prob. modelo vs. frecuencia real de cover):\n",
          dec.groupby("bin", observed=True).agg(n=("won", "size"), p_modelo=("p_win", "mean"),
                                               real=("won", "mean")).round(3).to_string())
    T.attrs["bets"] = B
    return B


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--desde", type=int, default=2012)
    ap.add_argument("--hasta", type=int, default=2025)
    ap.add_argument("--min-ev", type=float, default=0.03)
    ap.add_argument("--alpha", type=float, default=10.0)
    ap.add_argument("--modo", choices=["mercado", "modelo"], default="mercado")
    ap.add_argument("--peso-spread", type=float, default=0.15)
    ap.add_argument("--peso-total", type=float, default=0.10)
    ap.add_argument("--sin-qb", action="store_true", help="excluye el rating de QB (para comparar)")
    a = ap.parse_args()
    T = run(a.desde, a.hasta, a.min_ev, alpha=a.alpha, sin_qb=a.sin_qb, mode=a.modo,
            peso_spread=a.peso_spread, peso_total=a.peso_total, peso_tt=a.peso_total)
    T.to_csv("data/backtest_partidos.csv", index=False)
    T.attrs["bets"].to_csv("data/backtest_apuestas.csv", index=False)
