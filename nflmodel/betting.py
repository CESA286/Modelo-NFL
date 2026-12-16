"""Momios, valor esperado y tamaño de apuesta."""
from __future__ import annotations

import numpy as np
import pandas as pd


def american_to_decimal(odds):
    o = np.asarray(odds, float)
    return np.where(o > 0, 1 + o / 100, 1 + 100 / np.abs(o))


def implied_prob(odds):
    return 1 / american_to_decimal(odds)


def no_vig(odds_a, odds_b):
    """Probabilidad justa (sin comisión) del lado A en un mercado de 2 vías."""
    pa, pb = implied_prob(odds_a), implied_prob(odds_b)
    return pa / (pa + pb)


def prob_to_american(p):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return np.where(p >= 0.5, -100 * p / (1 - p), 100 * (1 - p) / p)


def ev(p_win, p_push, odds):
    """Valor esperado por unidad apostada (push devuelve la apuesta)."""
    dec = american_to_decimal(odds)
    p_lose = 1 - p_win - p_push
    return p_win * (dec - 1) - p_lose


def kelly(p_win, p_push, odds, fraction=0.25, cap=0.03):
    """Fracción de Kelly (por defecto 1/4 Kelly, tope 3% del bankroll)."""
    b = american_to_decimal(odds) - 1
    p_lose = 1 - p_win - p_push
    f = (b * p_win - p_lose) / b
    return np.clip(f * fraction, 0, cap)


def settle(outcome_gt, outcome_eq, odds):
    """Ganancia realizada por unidad: outcome_gt=ganó, outcome_eq=push."""
    dec = american_to_decimal(odds)
    return np.where(outcome_eq, 0.0, np.where(outcome_gt, dec - 1, -1.0))


def bet_candidates(tbl: pd.DataFrame, min_ev: float = 0.03) -> pd.DataFrame:
    """Expande cada partido en todas las apuestas posibles y calcula EV y Kelly."""
    rows = []
    for _, r in tbl.iterrows():
        h, a = r["home_team"], r["away_team"]
        sl, tl = r.get("spread_line"), r.get("total_line")
        def add(market, pick, line, pw, pp, odds):
            if pd.isna(pw) or pd.isna(odds):
                return
            rows.append(dict(game_id=r["game_id"], matchup=f"{a} @ {h}", market=market, pick=pick,
                             line=line, odds=odds, p_win=pw, p_push=pp,
                             ev=float(ev(pw, pp, odds)), stake=float(kelly(pw, pp, odds))))
        add("moneyline", h, None, r["p_home_win"], 0.0, r.get("home_moneyline"))
        add("moneyline", a, None, 1 - r["p_home_win"], 0.0, r.get("away_moneyline"))
        if pd.notna(sl) and pd.notna(r.get("p_home_cover")):
            pc, pp = r["p_home_cover"], r["p_spread_push"]
            add("spread", h, -sl, pc, pp, r.get("home_spread_odds", -110))
            add("spread", a, sl, 1 - pc - pp, pp, r.get("away_spread_odds", -110))
        if pd.notna(tl) and pd.notna(r.get("p_over")):
            po, pp = r["p_over"], r["p_total_push"]
            add("total", "Over", tl, po, pp, r.get("over_odds", -110))
            add("total", "Under", tl, 1 - po - pp, pp, r.get("under_odds", -110))
        for side, team in (("home", h), ("away", a)):
            if pd.notna(r.get(f"p_{side}_tt_over")):
                po, pp = r[f"p_{side}_tt_over"], r[f"p_{side}_tt_push"]
                ln = r[f"{side}_tt_line"]
                add("team_total", f"{team} Over", ln, po, pp, r.get(f"{side}_tt_over_odds", -110))
                add("team_total", f"{team} Under", ln, 1 - po - pp, pp, r.get(f"{side}_tt_under_odds", -110))
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    out["value"] = out["ev"] >= min_ev
    return out.sort_values("ev", ascending=False)
