"""Reparto de apuestas y de dinero por partido (BetMGM). Solo informativo: el modelo no lo usa.

Se captura a mano en data/apuestas_dinero.csv (una fila por partido y consulta; no borrar las viejas:
sirven para medir después si el reparto ayuda). Porcentajes del visitante en spread (sp_) y ganador
(ml_), y del over en el total (ov_): _b = % de apuestas, _d = % del dinero. El spread es el del visitante.
"""
import os

import pandas as pd

RUTA = "data/apuestas_dinero.csv"


def para_pagina(ids, ruta=RUTA):
    if not os.path.exists(ruta):
        return {}
    T = pd.read_csv(ruta)
    pct = ["sp_b", "sp_d", "ov_b", "ov_d", "ml_b", "ml_d"]
    malo = T[(T[pct] < 0).any(axis=1) | (T[pct] > 100).any(axis=1)]
    if len(malo):
        raise ValueError(f"Porcentajes fuera de 0-100: {list(malo.game_id)}")
    T = T[T.game_id.isin(set(ids))].sort_values("ts").drop_duplicates("game_id", keep="last")
    return {r["game_id"]: {k: (None if pd.isna(v) else v) for k, v in r.items() if k != "game_id"} for r in T.to_dict("records")}
