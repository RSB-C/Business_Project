"""Result figures, saved as PNG so they can go into the report."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.evaluation.metrics import error_breakdown  # noqa: E402

TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]  # fixed categorical order
ACTUAL = TEXT

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 150, "font.size": 10,
    "axes.edgecolor": GRID, "axes.labelcolor": TEXT_2, "axes.titlecolor": TEXT,
    "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "xtick.color": TEXT_2, "ytick.color": TEXT_2, "axes.grid": True, "grid.color": GRID,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
})


def _save(fig, out_dir: Path, name: str) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / name
    fig.tight_layout()
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    return path


def model_comparison(metrics: dict[str, dict], out_dir: Path) -> Path:
    names = list(metrics)
    vals = [metrics[n]["RMSPE"] for n in names]
    fig, ax = plt.subplots(figsize=(7, 3))
    bars = ax.barh(names[::-1], vals[::-1], color=SERIES[0], height=0.55)
    for b, v in zip(bars, vals[::-1]):
        ax.text(v, b.get_y() + b.get_height() / 2, f"  {v:.3f}", va="center", color=TEXT)
    ax.set_xlabel("RMSPE on 6-week hold-out (lower is better)")
    ax.set_title("Model comparison")
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, max(vals) * 1.2)
    return _save(fig, out_dir, "model_comparison.png")


def total_sales_over_time(pred: pd.DataFrame, model_cols: dict[str, str], out_dir: Path) -> Path:
    daily = pred.groupby("Date")[["Sales", *model_cols.values()]].sum() / 1e6
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(daily.index, daily["Sales"], color=ACTUAL, lw=2.4, label="Actual")
    for i, (label, col) in enumerate(model_cols.items()):
        ax.plot(daily.index, daily[col], color=SERIES[i], lw=1.6, label=label)
    ax.set_ylabel("Sales, all stores (EUR million)")
    ax.set_title("Hold-out period: actual vs forecast total daily sales")
    ax.legend(loc="upper left", ncol=4)
    fig.autofmt_xdate()
    return _save(fig, out_dir, "holdout_total_sales.png")


def breakdown_bars(pred: pd.DataFrame, model_cols: dict[str, str], by: str, out_dir: Path,
                   labels: dict | None = None) -> Path:
    frames = [error_breakdown(pred, col, by).assign(model=label) for label, col in model_cols.items()]
    table = pd.concat(frames).pivot(index=by, columns="model", values="RMSPE")[list(model_cols)]
    x = np.arange(len(table))
    width = 0.8 / len(model_cols)
    fig, ax = plt.subplots(figsize=(8, 3.6))
    for i, label in enumerate(model_cols):
        ax.bar(x + i * width - 0.4 + width / 2, table[label], width * 0.9, color=SERIES[i], label=label)
    ticks = [labels.get(k, k) if labels else k for k in table.index]
    ax.set_xticks(x, ticks)
    ax.set_ylabel("RMSPE")
    ax.set_title("Error by " + {"DayOfWeek": "day of week", "StoreType": "store type"}.get(by, by))
    ax.grid(axis="x", visible=False)
    ax.legend(ncol=len(model_cols), loc="upper left")
    return _save(fig, out_dir, f"rmspe_by_{by.lower()}.png")


def percent_error_hist(pred: pd.DataFrame, col: str, label: str, out_dir: Path) -> Path:
    pe = ((pred[col] - pred["Sales"]) / pred["Sales"]).clip(-0.6, 0.6) * 100
    fig, ax = plt.subplots(figsize=(7, 3.4))
    ax.hist(pe, bins=80, color=SERIES[0], edgecolor="white", linewidth=0.5)
    ax.axvline(0, color=TEXT, lw=1)
    ax.set_xlabel("Forecast error, % of actual sales (clipped at +/-60%)")
    ax.set_ylabel("Store-days")
    ax.set_title(f"Distribution of errors - {label}")
    return _save(fig, out_dir, "error_distribution.png")


def store_forecasts(pred: pd.DataFrame, stores: list[int], model_cols: dict[str, str], out_dir: Path,
                    name: str = "store_examples.png", titles: list[str] | None = None) -> Path:
    fig, axes = plt.subplots(len(stores), 1, figsize=(10, 2.8 * len(stores)), sharex=True, squeeze=False)
    for k, (ax, store) in enumerate(zip(axes[:, 0], stores)):
        s = pred[pred["Store"] == store].sort_values("Date")
        ax.plot(s["Date"], s["Sales"], color=ACTUAL, lw=2.2, marker="o", ms=3, label="Actual")
        for i, (label, col) in enumerate(model_cols.items()):
            ax.plot(s["Date"], s[col], color=SERIES[i], lw=1.5, label=label)
        ax.set_title(titles[k] if titles else f"Store {store}")
        ax.set_ylabel("Sales (EUR)")
    axes[0, 0].legend(ncol=len(model_cols) + 1, loc="upper left")
    fig.autofmt_xdate()
    return _save(fig, out_dir, name)


def feature_importance(importance: pd.Series, out_dir: Path, top: int = 15) -> Path:
    imp = importance.sort_values().tail(top)
    fig, ax = plt.subplots(figsize=(7, 0.32 * len(imp) + 1))
    ax.barh(imp.index, imp.values, color=SERIES[0], height=0.6)
    ax.set_xlabel("Increase in RMSPE when the feature is shuffled")
    ax.set_title("Permutation importance - gradient boosting")
    ax.grid(axis="y", visible=False)
    return _save(fig, out_dir, "feature_importance.png")
