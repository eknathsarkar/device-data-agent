"""Screening: statistical outliers on extracted parameters and an unsupervised curve-shape anomaly score.

  Parameter outliers: modified z-score M = 0.6745 (x - median) / MAD, flagged when |M| > 3.5
  (Iglewicz & Hoaglin, 1993; NIST/SEMATECH e-Handbook of Statistical Methods, sec. 1.3.5.17).
  Curve shape: every device's curve is resampled onto a common bias grid; for each device, PCA (SVD)
  is fitted on all *other* devices (leave-one-out) and the device's reconstruction error measures how
  unlike the population its curve is; the errors are then screened with the same modified z-score.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def modified_z(x) -> np.ndarray:
    x = np.asarray(x, float)
    med = np.nanmedian(x)
    mad = np.nanmedian(np.abs(x - med))
    if not np.isfinite(mad) or mad == 0:
        return np.zeros_like(x)
    return 0.6745 * (x - med) / mad


def parameter_outliers(table: pd.DataFrame, cols: list[str], thr: float = 3.5, min_n: int = 5,
                       log_cols: tuple = ()) -> dict:
    flags: dict = {}
    if len(table) < min_n:
        return flags
    for c in cols:
        if c not in table:
            continue
        vals = table[c].to_numpy(float)
        if c in log_cols:
            vals = np.log10(np.where(vals > 0, vals, np.nan))
        z = modified_z(vals)
        for dev, zi in zip(table["device"], z):
            if np.isfinite(zi) and abs(zi) > thr:
                flags.setdefault(dev, []).append(f"outlier in {c} (M = {zi:+.1f})")
    return flags


def _curve(dev, mtype, W_um):
    if mtype == "IdVg":
        sws = [s for s in dev.sweeps if {"Vg", "Id"} <= set(s.df)]
        if not sws:
            return None
        sw = max(sws, key=lambda s: abs(s.fixed.get("Vd", 0)))
        x = sw.df["Vg"].to_numpy(float)
        y = np.log10(np.clip(np.abs(sw.df["Id"].to_numpy(float)) / (W_um or 1.0), 1e-16, None))
        return x, y
    if mtype == "CV":
        sws = [s for s in dev.sweeps if {"V", "C"} <= set(s.df)]
        if not sws:
            return None
        sw = sws[0]
        c = sw.df["C"].to_numpy(float)
        return sw.df["V"].to_numpy(float), c / np.nanmax(c)
    if mtype == "IdVd":
        sws = [s for s in dev.sweeps if {"Vd", "Id"} <= set(s.df)]
        if not sws:
            return None
        sw = max(sws, key=lambda s: abs(s.fixed.get("Vg", 0)))
        i = np.abs(sw.df["Id"].to_numpy(float))
        return np.abs(sw.df["Vd"].to_numpy(float)), i / np.nanmax(i)
    return None


def curve_anomaly(devices, mtype: str, W_um=None, n_components: int = 2, thr: float = 3.5,
                  min_n: int = 6) -> tuple[dict, dict]:
    """Returns ({device: score}, {device: [flag]}). Needs >= min_n devices."""
    curves = {d.name: _curve(d, mtype, W_um) for d in devices}
    curves = {k: v for k, v in curves.items() if v is not None and v[0].size >= 5}
    if len(curves) < min_n:
        return {}, {}
    lo = max(np.nanmin(c[0]) for c in curves.values())
    hi = min(np.nanmax(c[0]) for c in curves.values())
    if not hi > lo:
        return {}, {}
    grid = np.linspace(lo, hi, 101)
    names = list(curves)
    X = np.array([np.interp(grid, *curves[n]) for n in names])
    # leave-one-out: the basis is learned without the curve being scored, so a strong outlier
    # cannot become a principal component and reconstruct itself
    err = np.empty(len(names))
    for j in range(len(names)):
        rest = np.delete(X, j, axis=0)
        mu = rest.mean(axis=0)
        _, _, Vt = np.linalg.svd(rest - mu, full_matrices=False)
        V = Vt[: min(n_components, rest.shape[0] - 1)]
        d = X[j] - mu
        err[j] = np.sqrt(np.mean((d - (d @ V.T) @ V) ** 2))
    z = modified_z(err)
    scores = dict(zip(names, err))
    flags = {n: [f"unusual curve shape (M = {zi:+.1f})"] for n, zi in zip(names, z) if zi > thr}
    return scores, flags
