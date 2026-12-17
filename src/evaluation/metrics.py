"""Metrics, significance testing and error analysis."""
from __future__ import annotations

import numpy as np
import pandas as pd


def rmspe(y_true, y_pred) -> float:
    """Root mean squared percentage error (official Kaggle metric). Zero-sales rows are ignored."""
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    mask = y_true > 0
    return float(np.sqrt(np.mean(((y_true[mask] - y_pred[mask]) / y_true[mask]) ** 2)))


def rmse(y_true, y_pred) -> float:
    return float(np.sqrt(np.mean((np.asarray(y_true, float) - np.asarray(y_pred, float)) ** 2)))


def mae(y_true, y_pred) -> float:
    return float(np.mean(np.abs(np.asarray(y_true, float) - np.asarray(y_pred, float))))


def mape(y_true, y_pred) -> float:
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    mask = y_true > 0
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])))


def r2(y_true, y_pred) -> float:
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - y_true.mean()) ** 2)
    return float(1 - ss_res / ss_tot) if ss_tot else float("nan")


def within_pct(y_true, y_pred, pct: float = 0.10) -> float:
    """Share of store-days forecast within +/- pct of actual sales: the 'accuracy' a manager sees."""
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    mask = y_true > 0
    return float(np.mean(np.abs(y_pred[mask] - y_true[mask]) / y_true[mask] <= pct))


def total_bias(y_true, y_pred) -> float:
    """Sum of forecasts over sum of actuals minus 1: positive = over-forecasting."""
    return float(np.sum(y_pred) / np.sum(y_true) - 1)


def all_metrics(y_true, y_pred) -> dict[str, float]:
    return {
        "RMSPE": rmspe(y_true, y_pred),
        "RMSE": rmse(y_true, y_pred),
        "MAE": mae(y_true, y_pred),
        "MAPE": mape(y_true, y_pred),
        "R2": r2(y_true, y_pred),
        "Within10pct": within_pct(y_true, y_pred, 0.10),
        "Bias": total_bias(y_true, y_pred),
    }


def paired_bootstrap_rmspe(df: pd.DataFrame, col_a: str, col_b: str, n: int = 1000,
                           seed: int = 42, group: str = "Store") -> dict[str, float]:
    """Bootstrap the RMSPE difference (a - b) by resampling whole stores.

    Resampling stores rather than rows respects the fact that days of one store
    are correlated. If the 95% interval excludes 0, model b is reliably better.
    """
    rng = np.random.default_rng(seed)
    d = df[df["Sales"] > 0]
    sq_a = ((d["Sales"] - d[col_a]) / d["Sales"]) ** 2
    sq_b = ((d["Sales"] - d[col_b]) / d["Sales"]) ** 2
    per_group = pd.DataFrame({"a": sq_a, "b": sq_b, "g": d[group]}).groupby("g").agg(["sum", "count"])
    sums_a = per_group[("a", "sum")].to_numpy()
    sums_b = per_group[("b", "sum")].to_numpy()
    counts = per_group[("a", "count")].to_numpy()
    k = len(counts)
    diffs = np.empty(n)
    for i in range(n):
        idx = rng.integers(0, k, k)
        c = counts[idx].sum()
        diffs[i] = np.sqrt(sums_a[idx].sum() / c) - np.sqrt(sums_b[idx].sum() / c)
    point = rmspe(d["Sales"], d[col_a]) - rmspe(d["Sales"], d[col_b])
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {"diff": float(point), "ci_low": float(lo), "ci_high": float(hi),
            "share_b_better": float(np.mean(diffs > 0))}


def error_breakdown(df: pd.DataFrame, pred_col: str, by: str) -> pd.DataFrame:
    """RMSPE, bias and row count of one model for each value of `by`."""
    d = df[df["Sales"] > 0]
    rows = []
    for key, g in d.groupby(by, observed=True):
        rows.append({by: key, "n": len(g), "RMSPE": rmspe(g["Sales"], g[pred_col]),
                     "Bias": total_bias(g["Sales"], g[pred_col])})
    return pd.DataFrame(rows)


def worst_stores(df: pd.DataFrame, pred_col: str, k: int = 10) -> pd.DataFrame:
    return error_breakdown(df, pred_col, "Store").sort_values("RMSPE", ascending=False).head(k)
