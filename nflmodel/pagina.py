"""Los picks EXACTOS que muestra la página (mismo cálculo que `compute()` en web/plantilla.html).

El registro guarda lo que sale de aquí, no un cálculo aparte. Si cambias `compute`, `refOf` o
`fairMedian` en la plantilla, cambia también este archivo: `verificar_registro.py` compara los dos
con un navegador real en cada actualización y, si no coinciden, detiene la publicación.
"""
from __future__ import annotations

import math

import numpy as np

W_SPREAD, W_TOTAL, CASA = 0.15, 0.10, "fanduel"     # valores con que abre la página
DIF_SENAL = 2.0     # puntos de diferencia entre la proyección y la línea para que haya señal


def ok(v) -> bool:
    return v is not None and v == v


def _erf(x):     # la misma aproximación que usa la página
    s, x = np.sign(x), np.abs(x)
    t = 1 / (1 + 0.3275911 * x)
    return s * (1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * np.exp(-x * x))


class Dist:
    def __init__(self, j):
        self.k = j["k0"] + np.arange(j["n"], dtype=float)
        self.mult, self.sig, self.memo = np.array(j["mult"], float), j["sigma"] * math.sqrt(2), {}

    def _at(self, loc):
        cdf = lambda x: 0.5 * (1 + _erf(x / self.sig))
        p = (cdf(self.k + 0.5 - loc) - cdf(self.k - 0.5 - loc)) * self.mult
        return p / p.sum()

    def pmf(self, mu):
        key = f"{mu:.4f}"
        if key not in self.memo:
            lo, hi = mu - 6, mu + 6
            peso = np.clip(mu - (self.k - 0.5), 0, 1)
            for _ in range(30):
                loc = (lo + hi) / 2
                if 1 - float((self._at(loc) * peso).sum()) > 0.5:
                    hi = loc
                else:
                    lo = loc
            self.memo[key] = self._at((lo + hi) / 2)
        return self.memo[key]

    def probs(self, mu, line):
        p = self.pmf(mu)
        o, e = float(p[self.k > line].sum()), float(p[self.k == line].sum())
        return o, e, 1 - o - e

    def win(self, mu):
        o, e, _ = self.probs(mu, 0)
        return o + e / 2


dec = lambda o: 1 + o / 100 if o > 0 else 1 + 100 / abs(o)
novig = lambda a, b: (1 / dec(a)) / (1 / dec(a) + 1 / dec(b))
ev = lambda pw, pp, o: pw * (dec(o) - 1) - (1 - pw - pp)


def _justa(D, line, a, b):
    """Línea justa: la mediana con la que cada lado vale lo que dice su precio sin comisión."""
    if not (ok(line) and ok(a) and ok(b)):
        return line
    q, lo, hi = novig(a, b), line - 8, line + 8
    for _ in range(40):
        mid = (lo + hi) / 2
        o, _e, u = D.probs(mid, line)
        if o / (o + u) < q:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


class Pagina:
    """data: el mismo diccionario que se incrusta en la página (partidos, casas, dist)."""

    def __init__(self, data: dict):
        self.M, self.T = Dist(data["dist"]["margen_mkt"]), Dist(data["dist"]["total_mkt"])
        self.casas = data.get("casas") or {}
        hay = {b for c in self.casas.values() for b in c}
        self.casa = CASA if CASA in hay else "consenso"

    def lineas(self, g, casa):
        L = dict(g["lineas"])
        for k, v in (self.casas.get(g["id"], {}).get(casa) or {}).items():
            if ok(v):
                L[k] = v
        return L

    def referencia(self, g):
        p, c = self.casas.get(g["id"], {}).get("pinnacle"), g["lineas"]
        pick = lambda k: p[k] if p and ok(p.get(k)) else c.get(k)
        src = p if p and ok(p.get("spread_line")) else c
        tsrc = p if p and ok(p.get("total_line")) else c
        ml = ("home_moneyline", "away_moneyline")
        mh, ma = [p[k] for k in ml] if p and all(ok(p.get(k)) for k in ml) else [c.get(k) for k in ml]
        sl, tl = pick("spread_line"), pick("total_line")
        return {"mlh": mh, "mla": ma,
                "sl": _justa(self.M, sl, src.get("home_spread_odds"), src.get("away_spread_odds")),
                "tl": _justa(self.T, tl, tsrc.get("over_odds"), tsrc.get("under_odds"))}

    def calcula(self, g, L, ref):
        m, tot = g["pts_local"] - g["pts_visita"], g["pts_local"] + g["pts_visita"]
        sl, tl = L.get("spread_line"), L.get("total_line")
        rsl, rtl = ref["sl"] if ok(ref["sl"]) else sl, ref["tl"] if ok(ref["tl"]) else tl
        R = {"pw": self.M.win(m), "pc": None, "po": None}
        if ok(rsl):
            fm = rsl + W_SPREAD * (m - rsl)
            p = self.M.win(fm)
            a, b = (ref["mlh"], ref["mla"]) if ok(ref["mlh"]) and ok(ref["mla"]) else (L.get("home_moneyline"), L.get("away_moneyline"))
            if ok(a) and ok(b):
                p = min(0.99, max(0.01, novig(a, b) + p - self.M.win(rsl)))
            R["pw"] = p
            if ok(sl):
                R["pc"], R["pcp"], _ = self.M.probs(fm, sl)
        if ok(tl):
            R["po"], R["pop"], _ = self.T.probs(rtl + W_TOTAL * (tot - rtl), tl)
        B = {}

        def add(key, line, pw, pp, o):
            if ok(pw) and ok(o):
                B[key] = {"linea": line, "p": pw, "momio": float(o), "ev": ev(pw, pp, o)}
        add("mlh", None, R["pw"], 0, L.get("home_moneyline"))
        add("mla", None, 1 - R["pw"], 0, L.get("away_moneyline"))
        if ok(R["pc"]):
            add("sph", -sl, R["pc"], R["pcp"], L.get("home_spread_odds"))
            add("spa", sl, 1 - R["pc"] - R["pcp"], R["pcp"], L.get("away_spread_odds"))
        if ok(R["po"]):
            add("ov", tl, R["po"], R["pop"], L.get("over_odds"))
            add("un", tl, 1 - R["po"] - R["pop"], R["pop"], L.get("under_odds"))
        return R, B

    def picks(self, g) -> dict:
        h, a, gid = g["local"], g["visita"], g["id"]
        L = self.lineas(g, self.casa)
        for c in ("home_spread_odds", "away_spread_odds", "over_odds", "under_odds"):
            if not ok(L.get(c)):
                L[c] = -110
        ref = self.referencia(g)
        R, B = self.calcula(g, L, ref)
        m, tot = g["pts_local"] - g["pts_visita"], g["pts_local"] + g["pts_visita"]
        casa_local = R["pw"] >= 0.5
        sl, tl = L.get("spread_line"), L.get("total_line")
        out = {"id": gid, "temp": g["temporada"], "sem": g["semana"], "local": h, "visita": a, "fecha": g["fecha"],
               "qb": {"local": g.get("qb_local"), "visita": g.get("qb_visita")},
               "ml": {"pick": h if casa_local else a, "p": round(max(R["pw"], 1 - R["pw"]), 4),
                      "fav_mercado": (h if sl > 0 else a) if ok(sl) and sl != 0 else None, "local": casa_local,
                      "momio": L.get("home_moneyline" if casa_local else "away_moneyline")}}
        if ok(R["pc"]):
            pa = 1 - R["pc"] - R["pcp"]
            s = R["pc"] >= pa
            out["sp"] = {"pick": h if s else a, "linea": float(-sl if s else sl), "p": round(R["pc"] if s else pa, 4),
                         "push": round(R["pcp"], 4), "momio": float(L["home_spread_odds" if s else "away_spread_odds"]),
                         "dif": round(abs(m - sl), 2), "linea_fav": float(abs(sl))}
        if ok(R["po"]):
            pu = 1 - R["po"] - R["pop"]
            s = R["po"] >= pu
            out["tot"] = {"pick": "Over" if s else "Under", "linea": float(tl), "p": round(R["po"] if s else pu, 4),
                          "push": round(R["pop"], 4), "momio": float(L["over_odds" if s else "under_odds"]), "dif": round(abs(tot - tl), 2)}
        out["valor"] = []      # la regla anterior (EV >= 3%) se retiró el 26-dic-2026
        # señal: la proyección propia difiere 2+ puntos de la línea (se congela en registro.py si es temprana)
        out["senal"] = []
        m0 = m - (g.get("aj") or 0)      # sin el ajuste por lesiones: la señal es temprana y ese reporte aún no existe
        if ok(sl) and abs(m0 - sl) >= DIF_SENAL:
            s = m0 > sl
            out["senal"].append({"mercado": "spread", "pick": h if s else a, "linea": float(-sl if s else sl),
                                 "momio": float(L["home_spread_odds" if s else "away_spread_odds"]), "dif": round(abs(m0 - sl), 2)})
        if ok(tl) and abs(tot - tl) >= DIF_SENAL:
            s = tot > tl
            out["senal"].append({"mercado": "total", "pick": "Over" if s else "Under", "linea": float(tl),
                                 "momio": float(L["over_odds" if s else "under_odds"]), "dif": round(abs(tot - tl), 2)})
        for x in out["senal"]:
            x["casa"] = self.casa if ok((self.casas.get(gid, {}).get(self.casa) or {}).get("spread_line" if x["mercado"] == "spread" else "total_line")) else "consenso"
        return out


def picks_de_pagina(data: dict) -> dict:
    P = Pagina(data)
    return {g["id"]: P.picks(g) for g in data["partidos"]}
