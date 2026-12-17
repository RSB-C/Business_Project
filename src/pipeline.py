"""End-to-end pipeline: load -> validate -> clean -> features -> train -> evaluate -> save.

Usage:
    python -m src.pipeline              # full run
    python -m src.pipeline --sample 200 # quick run on 200 stores
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.config import load_config, resolve
from src.data.clean import clean_store, clean_train, filter_for_training, merge_store
from src.data.load import load_store, load_test, load_train
from src.data.validate import validate
from src.evaluation import plots
from src.evaluation.metrics import (all_metrics, error_breakdown, paired_bootstrap_rmspe, rmspe,
                                    worst_stores)
from src.features.build import (FEATURES, add_closure_features, build_features, fit_store_stats,
                                time_split)
from src.models.models import build_models, save_model

PRED_COLS = {"baseline": "pred_baseline", "ridge": "pred_ridge", "gradient_boosting": "pred_gbm"}
LABELS = {"baseline": "Baseline", "ridge": "Ridge", "gradient_boosting": "Gradient boosting"}
DOW = {1: "Mon", 2: "Tue", 3: "Wed", 4: "Thu", 5: "Fri", 6: "Sat", 7: "Sun"}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def prepare(config: dict, train_raw: pd.DataFrame, store_raw: pd.DataFrame):
    """Validate, clean and split. Returns full-calendar train/holdout frames and the store table."""
    report = validate(train_raw, store_raw)
    for w in report.warnings:
        log(f"validation warning: {w}")
    train = clean_train(train_raw)
    store = clean_store(store_raw)
    full = add_closure_features(merge_store(train, store))
    tr, ho, cutoff = time_split(full, config["split"]["holdout_weeks"])
    return tr, ho, store, cutoff, report


def permutation_importance(model, X: pd.DataFrame, y: pd.Series, seed: int = 42) -> pd.Series:
    rng = np.random.default_rng(seed)
    base = rmspe(y, model.predict(X))
    out = {}
    for f in FEATURES:
        Xp = X.copy()
        Xp[f] = rng.permutation(Xp[f].to_numpy())
        out[f] = rmspe(y, model.predict(Xp)) - base
    return pd.Series(out)


def run(config: dict | None = None, sample_stores: int | None = None,
        train_raw: pd.DataFrame | None = None, store_raw: pd.DataFrame | None = None,
        make_figures: bool = True) -> dict:
    config = config or load_config()
    seed = config["project"]["random_seed"]
    target = config["features"]["target"]
    models_dir = resolve(config["output"]["models_dir"])
    fig_dir = resolve(config["output"]["figures_dir"])
    processed = resolve(config["data"]["processed_dir"])
    processed.mkdir(parents=True, exist_ok=True)

    # 1. Load
    log("loading data")
    train_raw = load_train(config) if train_raw is None else train_raw
    store_raw = load_store(config) if store_raw is None else store_raw
    if sample_stores:
        keep = np.random.default_rng(seed).choice(store_raw["Store"].unique(), sample_stores, replace=False)
        train_raw = train_raw[train_raw["Store"].isin(keep)]
        store_raw = store_raw[store_raw["Store"].isin(keep)]

    # 2-3. Validate, clean, split
    log("validating and cleaning")
    tr_full, ho_full, store, cutoff, report = prepare(config, train_raw, store_raw)
    (processed / "validation_report.json").write_text(json.dumps(report.to_dict(), indent=2))
    log(f"train until {cutoff.date()}, hold-out {ho_full['Date'].min().date()} - {ho_full['Date'].max().date()}")

    # 4. Features (store statistics learned from the training period only)
    stats = fit_store_stats(tr_full)
    tr = build_features(filter_for_training(tr_full), stats)
    ho = build_features(filter_for_training(ho_full), stats)
    log(f"training rows {len(tr):,}, hold-out rows {len(ho):,}")

    # 5. Train and predict
    models = build_models(config)
    metrics, timings = {}, {}
    for key, model in models.items():
        t0 = time.time()
        model.fit(tr, tr[target])
        ho[PRED_COLS[key]] = model.predict(ho)
        timings[key] = round(time.time() - t0, 1)
        metrics[LABELS[key]] = all_metrics(ho[target], ho[PRED_COLS[key]])
        log(f"{LABELS[key]}: RMSPE {metrics[LABELS[key]]['RMSPE']:.4f} ({timings[key]}s)")
        save_model(model, models_dir / f"{key}.joblib")

    # 6. Critical evaluation
    n_boot = config["evaluation"]["bootstrap_samples"]
    significance = {
        "ridge_vs_baseline": paired_bootstrap_rmspe(ho, "pred_baseline", "pred_ridge", n_boot, seed),
        "gbm_vs_baseline": paired_bootstrap_rmspe(ho, "pred_baseline", "pred_gbm", n_boot, seed),
        "gbm_vs_ridge": paired_bootstrap_rmspe(ho, "pred_ridge", "pred_gbm", n_boot, seed),
    }
    best = min(metrics, key=lambda m: metrics[m]["RMSPE"])
    best_col = PRED_COLS[[k for k, v in LABELS.items() if v == best][0]]
    ho["DayName"] = ho["DayOfWeek"].map(DOW)
    breakdowns = {
        by: error_breakdown(ho, best_col, by).to_dict(orient="records")
        for by in ["StoreType", "Assortment", "Promo", "DayOfWeek", "StateHoliday", "SchoolHoliday"]
    }
    worst = worst_stores(ho, best_col, 10)

    sample = ho.sample(min(len(ho), 60_000), random_state=seed)
    importance = permutation_importance(models["gradient_boosting"], sample, sample[target], seed)

    results = {
        "dataset": {"train_rows": len(tr), "holdout_rows": len(ho), "stores": int(ho["Store"].nunique()),
                    "cutoff": str(cutoff.date()), "holdout_start": str(ho["Date"].min().date()),
                    "holdout_end": str(ho["Date"].max().date())},
        "metrics": metrics,
        "best_model": best,
        "training_seconds": {LABELS[k]: v for k, v in timings.items()},
        "significance": significance,
        "breakdowns": breakdowns,
        "worst_stores": worst.to_dict(orient="records"),
        "feature_importance": importance.sort_values(ascending=False).round(5).to_dict(),
        "success_threshold_rmspe": config["evaluation"]["success_threshold_rmspe"],
    }
    metrics_path = resolve(config["output"]["metrics_file"])
    metrics_path.write_text(json.dumps(results, indent=2, default=str))
    keep_cols = ["Store", "Date", "DayOfWeek", "Promo", "StateHoliday", "SchoolHoliday", "StoreType",
                 "Assortment", target, *PRED_COLS.values()]
    ho[keep_cols].to_csv(resolve(config["output"]["predictions_file"]), index=False)
    joblib.dump(stats, models_dir / "store_stats.joblib")

    # 7. Figures
    if make_figures:
        log("drawing figures")
        cols = {LABELS[k]: v for k, v in PRED_COLS.items()}
        plots.model_comparison(metrics, fig_dir)
        plots.total_sales_over_time(ho, cols, fig_dir)
        plots.breakdown_bars(ho, cols, "StoreType", fig_dir)
        plots.breakdown_bars(ho, cols, "DayOfWeek", fig_dir, labels=DOW)
        plots.percent_error_hist(ho, best_col, best, fig_dir)
        plots.feature_importance(importance, fig_dir)
        typical = error_breakdown(ho, best_col, "Store").sort_values("RMSPE")
        median_store = int(typical.iloc[len(typical) // 2]["Store"])
        worst_store = int(worst.iloc[0]["Store"])
        plots.store_forecasts(ho, [median_store, worst_store], cols, fig_dir,
                              titles=[f"Typical store ({median_store})", f"Worst store ({worst_store})"])

    log(f"done. best model: {best}. results in {metrics_path}")
    return results


def forecast_future(config: dict | None = None) -> Path:
    """Refit the gradient boosting model on all history and forecast the Kaggle test period."""
    config = config or load_config()
    target = config["features"]["target"]
    train = clean_train(load_train(config))
    store = clean_store(load_store(config))
    test = load_test(config)
    test["Open"] = test["Open"].fillna(1)
    test[target] = np.nan
    test["StateHoliday"] = test["StateHoliday"].astype(str)
    full = add_closure_features(merge_store(pd.concat([train, test.drop(columns="Id")], ignore_index=True), store))
    hist = full[full["Date"] <= train["Date"].max()]
    fut = full[full["Date"] > train["Date"].max()].merge(test[["Store", "Date", "Id"]], on=["Store", "Date"])
    stats = fit_store_stats(hist)
    model = build_models(config)["gradient_boosting"]
    X = build_features(filter_for_training(hist), stats)
    model.fit(X, X[target])
    F = build_features(fut, stats)
    F["Forecast"] = np.where(F["Open"] == 1, model.predict(F), 0.0)
    models_dir = resolve(config["output"]["models_dir"])
    save_model(model, models_dir / "final_model.joblib")
    joblib.dump(stats, models_dir / "final_store_stats.joblib")
    out = resolve(config["data"]["processed_dir"]) / "future_forecast.csv"
    F[["Id", "Store", "Date", "Open", "Promo", "Forecast"]].sort_values(["Store", "Date"]).to_csv(out, index=False)
    log(f"future forecast written to {out}")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Rossmann sales forecasting pipeline")
    parser.add_argument("--config", default=None)
    parser.add_argument("--sample", type=int, default=None, help="use only N random stores (quick run)")
    parser.add_argument("--no-future", action="store_true", help="skip the final refit and test-set forecast")
    args = parser.parse_args()
    config = load_config(args.config)
    run(config, sample_stores=args.sample)
    test_path = resolve(config["data"]["raw_dir"]) / config["data"]["test_file"]
    if not args.no_future and not args.sample and test_path.exists():
        forecast_future(config)


if __name__ == "__main__":
    main()
