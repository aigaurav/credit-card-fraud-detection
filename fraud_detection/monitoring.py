"""Data drift checks with the Population Stability Index (PSI).

PSI < 0.1: stable, 0.1-0.25: moderate shift, > 0.25: significant shift (retrain / investigate).
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def psi(reference, current, bins: int = 10) -> float:
    reference = np.asarray(reference, dtype=float)
    current = np.asarray(current, dtype=float)
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    ref = np.histogram(reference, edges)[0] / len(reference)
    cur = np.histogram(current, edges)[0] / max(len(current), 1)
    ref, cur = np.clip(ref, 1e-6, None), np.clip(cur, 1e-6, None)
    return float(np.sum((cur - ref) * np.log(cur / ref)))


def drift_report(reference: pd.DataFrame, current: pd.DataFrame, columns=None) -> pd.DataFrame:
    columns = columns or [c for c in reference.columns if c in current.columns and c != "Class"]
    rows = []
    for c in columns:
        v = psi(reference[c], current[c])
        status = "stable" if v < 0.1 else "moderate" if v < 0.25 else "significant"
        rows.append({"feature": c, "psi": round(v, 4), "status": status})
    return pd.DataFrame(rows).sort_values("psi", ascending=False, ignore_index=True)
