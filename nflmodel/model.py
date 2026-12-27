"""Modelo de puntos por equipo y distribuciones de margen / total / total por equipo.

1) Ridge sobre features pre-partido -> puntos esperados de cada equipo.
2) Para convertir medias en probabilidades se usa la distribución empírica condicional:
   los resultados REALES (enteros) de partidos históricos cuya predicción fue parecida,
   ponderados con un kernel gaussiano. Así se respetan los 'números clave' (3, 7, 10...)
   y las probabilidades de push en líneas enteras.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .features import FEATURES, MARKET_FEATURES, QB_FEATURES


class KernelDist:
    """Distribución discreta de un resultado entero (margen, total o puntos de un equipo).

    pmf(k | mu) ∝ Normal(k; mu, sigma) * mult[k]

    - sigma: desviación de los residuos históricos (resultado - predicción).
    - mult[k]: cuánto más (o menos) frecuente es el valor k de lo que diría la normal,
      estimado con todos los partidos de entrenamiento. Captura los números clave
      (margen 3, 7, 10; puntos 17, 20, 24...) y valores casi imposibles (1 punto).
    `bandwidth` se conserva por compatibilidad; no se usa.
    """

    def __init__(self, pred, actual, bandwidth=None, symmetric=False, smooth=20.0):
        pred = np.asarray(pred, float)
        actual = np.asarray(actual, float)
        self.sigma = float(np.std(actual - pred))
        lo, hi = int(min(actual.min(), pred.min()) - 25), int(max(actual.max(), pred.max()) + 25)
        self.k = np.arange(lo, hi + 1)
        # conteo esperado bajo la normal vs. observado
        cdf = lambda x: 0.5 * (1 + _erf(x / (self.sigma * np.sqrt(2))))
        exp = np.zeros(len(self.k))
        for mu in pred:
            exp += cdf(self.k + 0.5 - mu) - cdf(self.k - 0.5 - mu)
        obs = np.bincount((actual - lo).astype(int), minlength=len(self.k)).astype(float)
        if symmetric:  # margen: el patrón de números clave es simétrico en |k|
            ak = np.abs(self.k)
            obs_s = pd.Series(obs).groupby(ak).transform("sum").to_numpy()
            exp_s = pd.Series(exp).groupby(ak).transform("sum").to_numpy()
            obs, exp = obs_s, exp_s
        self.mult = (obs + 0.5) / (exp + 0.5)
        wgt = exp / (exp + smooth)  # suavizado hacia 1 donde hay pocos datos
        self.mult = wgt * self.mult + (1 - wgt) * 1.0
        self._cdf = cdf

    def _pmf_at(self, loc: float) -> np.ndarray:
        p = (self._cdf(self.k + 0.5 - loc) - self._cdf(self.k - 0.5 - loc)) * self.mult
        return p / p.sum()

    def pmf(self, mu: float) -> np.ndarray:
        """pmf cuya MEDIANA (continua) es mu.

        Las líneas de las casas funcionan como medianas, y la regresión del modelo
        también se interpreta así; con esto, proyección == línea => 50/50.
        """
        lo, hi = mu - 6.0, mu + 6.0
        for _ in range(30):
            loc = 0.5 * (lo + hi)
            p = self._pmf_at(loc)
            # CDF "continua": cada entero reparte su masa en [k-0.5, k+0.5]
            frac = np.clip(mu - (self.k - 0.5), 0.0, 1.0)
            m = 1.0 - float(np.sum(p * frac))  # P(Y_cont > mu)
            if m > 0.5:
                hi = loc
            else:
                lo = loc
        return self._pmf_at(0.5 * (lo + hi))

    def probs(self, mu: float, line: float) -> tuple[float, float, float]:
        """(P(Y>line), P(Y=line), P(Y<line))."""
        p = self.pmf(mu)
        over = float(p[self.k > line].sum())
        push = float(p[self.k == line].sum())
        return over, push, 1.0 - over - push


def _erf(x):
    from scipy.special import erf
    return erf(x)


class NFLModel:
    """mode='mercado': media final = línea + peso*(modelo - línea), con distribuciones
    construidas sobre líneas de cierre históricas (bien calibradas).
    mode='modelo': usa solo la proyección propia."""

    def __init__(self, alpha: float = 10.0, features=None, mode: str = "mercado",
                 peso_spread: float = 0.15, peso_total: float = 0.10, peso_tt: float = 0.10):
        self.features = features  # None => FEATURES + QB_FEATURES + MARKET_FEATURES si existen
        self.alpha = alpha
        self.mode = mode
        self.w = dict(spread=peso_spread, total=peso_total, tt=peso_tt)

    def _resolve(self, df):
        if self.features is None:
            self.features = FEATURES + [c for c in QB_FEATURES + MARKET_FEATURES if c in df.columns]

    def _prep(self, df: pd.DataFrame) -> pd.DataFrame:
        X = df[self.features].astype(float).copy()
        return X.fillna(self.fill_)

    def fit(self, long: pd.DataFrame, lines: pd.DataFrame | None = None) -> "NFLModel":
        self._resolve(long)
        tr = long[long["points"].notna() & long["r_points"].notna() & long["r_off_epa"].notna()]
        self.fill_ = tr[self.features].astype(float).median()
        self.reg_ = make_pipeline(StandardScaler(), Ridge(alpha=self.alpha))
        self.reg_.fit(self._prep(tr), tr["points"])
        tr = tr.assign(pred=self.reg_.predict(self._prep(tr)))
        g = paired(tr)
        self.margin_ = KernelDist(g["pred_home"] - g["pred_away"], g["home_score"] - g["away_score"], symmetric=True)
        self.total_ = KernelDist(g["pred_home"] + g["pred_away"], g["home_score"] + g["away_score"], 1.5)
        self.team_ = KernelDist(tr["pred"], tr["points"], 1.0)
        self.n_train_ = len(g)
        if lines is not None:  # distribuciones condicionadas a la línea de cierre
            gl = g.merge(lines[["game_id", "spread_line", "total_line"]], on="game_id").dropna()
            hs, as_ = gl["home_score"], gl["away_score"]
            self.margin_mkt_ = KernelDist(gl["spread_line"], hs - as_, symmetric=True)
            self.total_mkt_ = KernelDist(gl["total_line"], hs + as_, 1.0)
            imp_h = (gl["total_line"] + gl["spread_line"]) / 2
            imp_a = (gl["total_line"] - gl["spread_line"]) / 2
            self.team_mkt_ = KernelDist(np.r_[imp_h, imp_a], np.r_[hs, as_], 0.75)
        elif self.mode == "mercado":
            raise ValueError("mode='mercado' requiere `lines` en fit()")
        return self

    def predict_points(self, long: pd.DataFrame) -> pd.Series:
        return pd.Series(self.reg_.predict(self._prep(long)), index=long.index)

    def coefficients(self) -> pd.Series:
        r = self.reg_[-1]
        return pd.Series(r.coef_, index=self.features).sort_values(key=abs, ascending=False)

    def game_table(self, long: pd.DataFrame, lines: pd.DataFrame) -> pd.DataFrame:
        """Tabla a nivel partido con todas las probabilidades de mercado.

        `lines`: game_id + spread_line, total_line, (opcional) home_tt_line, away_tt_line y momios.
        """
        df = long.assign(pred=self.predict_points(long))
        g = paired(df).merge(lines, on="game_id", how="left")
        rows = []
        for _, r in g.iterrows():
            mh, ma = r["pred_home"], r["pred_away"]
            m, tot = mh - ma, mh + ma
            pw, pt, pl = self.margin_.probs(m, 0.0)
            d = {
                "game_id": r["game_id"],
                "pred_home_pts": mh, "pred_away_pts": ma,
                "pred_margin": m, "pred_total": tot,
                "p_home_win": pw + 0.5 * pt,
            }
            mkt = self.mode == "mercado"
            if pd.notna(r.get("spread_line")):
                sl = r["spread_line"]
                if mkt:
                    m = sl + self.w["spread"] * (m - sl)
                    pw, pt, _ = self.margin_mkt_.probs(m, 0.0)
                    p_fin = pw + 0.5 * pt
                    # Ancla en el moneyline sin comisión (si existe) y suma solo el
                    # desplazamiento que aporta el modelo: evita el sesgo favorito/longshot.
                    hml, aml = r.get("home_moneyline"), r.get("away_moneyline")
                    if pd.notna(hml) and pd.notna(aml):
                        b0, t0, _ = self.margin_mkt_.probs(sl, 0.0)
                        p_fin = float(np.clip(_novig(hml, aml) + p_fin - (b0 + 0.5 * t0), 0.01, 0.99))
                    d.update(final_margin=m, p_home_win=p_fin)
                dist = self.margin_mkt_ if mkt else self.margin_
                c, p, _ = dist.probs(m, sl)
                d.update(p_home_cover=c, p_spread_push=p)
            if pd.notna(r.get("total_line")):
                tl = r["total_line"]
                if mkt:
                    tot = tl + self.w["total"] * (tot - tl)
                    d.update(final_total=tot)
                dist = self.total_mkt_ if mkt else self.total_
                o, p, _ = dist.probs(tot, tl)
                d.update(p_over=o, p_total_push=p)
                # total por equipo implícito por el mercado (si no hay línea propia)
                if pd.notna(r.get("spread_line")):
                    htt = r.get("home_tt_line", np.nan)
                    att = r.get("away_tt_line", np.nan)
                    htt = htt if pd.notna(htt) else _tt((r["total_line"] + r["spread_line"]) / 2)
                    att = att if pd.notna(att) else _tt((r["total_line"] - r["spread_line"]) / 2)
                    dist = self.team_
                    if mkt:
                        ih = (r["total_line"] + r["spread_line"]) / 2
                        ia = (r["total_line"] - r["spread_line"]) / 2
                        mh = ih + self.w["tt"] * (mh - ih)
                        ma = ia + self.w["tt"] * (ma - ia)
                        d.update(final_home_pts=mh, final_away_pts=ma)
                        dist = self.team_mkt_
                    oh, ph, _ = dist.probs(mh, htt)
                    oa, pa, _ = dist.probs(ma, att)
                    d.update(home_tt_line=htt, away_tt_line=att, p_home_tt_over=oh, p_home_tt_push=ph,
                             p_away_tt_over=oa, p_away_tt_push=pa)
            rows.append(d)
        out = g.drop(columns=["pred_home", "pred_away"]).merge(pd.DataFrame(rows), on="game_id",
                                                               suffixes=("_in", ""))
        return out.drop(columns=[c for c in out if c.endswith("_in")])


def _novig(home_odds, away_odds) -> float:
    imp = lambda o: 100 / (o + 100) if o > 0 else -o / (-o + 100)
    a, b = imp(home_odds), imp(away_odds)
    return a / (a + b)


def _tt(x: float) -> float:
    """Total por equipo implícito -> medio punto más cercano (sin sesgo sistemático)."""
    return float(np.floor(x * 2 + 0.5) / 2)


def paired(long: pd.DataFrame) -> pd.DataFrame:
    """Une filas local/visitante en una fila por partido."""
    h = long[long["side"] == "home"]
    a = long[long["side"] == "away"]
    keep = ["game_id", "season", "week", "gameday", "team", "points"]
    if "pred" in long:
        keep.append("pred")
    g = h[keep].merge(a[["game_id", "team", "points"] + (["pred"] if "pred" in long else [])],
                      on="game_id", suffixes=("_h", "_a"))
    g = g.rename(columns={"team_h": "home_team", "team_a": "away_team", "points_h": "home_score",
                          "points_a": "away_score", "pred_h": "pred_home", "pred_a": "pred_away"})
    return g
