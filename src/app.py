"""Streamlit app: explore model results and plan a store's next 6 weeks.

Run after the pipeline:  streamlit run src/app.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from src.config import load_config, resolve  # noqa: E402
from src.data.clean import clean_store, clean_train, merge_store  # noqa: E402
from src.data.load import load_store, load_train  # noqa: E402
from src.evaluation.metrics import all_metrics  # noqa: E402
from src.features.build import add_closure_features, build_features  # noqa: E402

CONFIG = load_config()
MODELS_DIR = resolve(CONFIG["output"]["models_dir"])
FIG_DIR = resolve(CONFIG["output"]["figures_dir"])
PRED_COLS = {"Baseline": "pred_baseline", "Ridge": "pred_ridge", "Gradient boosting": "pred_gbm"}
COLORS = ["#191919", "#257de0", "#f47230", "#00b894"]

st.set_page_config(page_title="Rossmann sales forecast", layout="wide")


@st.cache_data
def load_results():
    metrics_path = resolve(CONFIG["output"]["metrics_file"])
    if not metrics_path.exists():
        return None, None
    preds = pd.read_csv(resolve(CONFIG["output"]["predictions_file"]), parse_dates=["Date"])
    return json.loads(metrics_path.read_text()), preds


@st.cache_data
def load_history():
    train = clean_train(load_train(CONFIG))
    store = clean_store(load_store(CONFIG))
    return train, store


@st.cache_resource
def load_forecaster():
    final = MODELS_DIR / "final_model.joblib"
    if final.exists():
        return joblib.load(final), joblib.load(MODELS_DIR / "final_store_stats.joblib"), "all history"
    return (joblib.load(MODELS_DIR / "gradient_boosting.joblib"),
            joblib.load(MODELS_DIR / "store_stats.joblib"), "history up to the hold-out cut-off")


results, preds = load_results()
st.title("Rossmann daily sales forecast")
if results is None:
    st.error("No results yet. Run `python -m src.pipeline` first.")
    st.stop()

tab_perf, tab_store, tab_plan = st.tabs(["Model performance", "Store explorer", "Plan next 6 weeks"])

with tab_perf:
    d = results["dataset"]
    st.caption(f"Hold-out: {d['holdout_start']} to {d['holdout_end']} - {d['holdout_rows']:,} open store-days "
               f"in {d['stores']:,} stores. Models were trained only on data up to {d['cutoff']}.")
    table = pd.DataFrame(results["metrics"]).T[["RMSPE", "RMSE", "MAE", "Within10pct", "Bias", "R2"]]
    st.dataframe(table.style.format({"RMSPE": "{:.4f}", "RMSE": "{:,.0f}", "MAE": "{:,.0f}",
                                     "Within10pct": "{:.1%}", "Bias": "{:+.2%}", "R2": "{:.3f}"}),
                 width="stretch")
    best = results["best_model"]
    st.success(f"Best model: **{best}** (RMSPE {results['metrics'][best]['RMSPE']:.4f}).")
    sig = results["significance"]["gbm_vs_baseline"]
    st.write(f"Gradient boosting vs baseline: RMSPE lower by {sig['diff']:.4f} "
             f"(95% bootstrap CI {sig['ci_low']:.4f} to {sig['ci_high']:.4f}).")
    cols = st.columns(2)
    for i, name in enumerate(["model_comparison", "holdout_total_sales", "rmspe_by_storetype",
                              "rmspe_by_dayofweek", "error_distribution", "feature_importance"]):
        path = FIG_DIR / f"{name}.png"
        if path.exists():
            cols[i % 2].image(str(path), width="stretch")

with tab_store:
    stores = sorted(preds["Store"].unique())
    store_id = st.selectbox("Store", stores, index=0)
    s = preds[preds["Store"] == store_id].sort_values("Date")
    chart = s.set_index("Date")[["Sales", *PRED_COLS.values()]].rename(
        columns={v: k for k, v in PRED_COLS.items()} | {"Sales": "Actual"})
    st.line_chart(chart, color=COLORS)
    rows = {name: all_metrics(s["Sales"], s[col]) for name, col in PRED_COLS.items()}
    st.dataframe(pd.DataFrame(rows).T[["RMSPE", "MAE", "Within10pct", "Bias"]]
                 .style.format({"RMSPE": "{:.4f}", "MAE": "{:,.0f}", "Within10pct": "{:.1%}", "Bias": "{:+.2%}"}),
                 width="stretch")
    info = s.iloc[0]
    st.caption(f"Store type {info['StoreType']}, assortment {info['Assortment']}. "
               f"Hold-out sales total EUR {s['Sales'].sum():,.0f}.")

with tab_plan:
    st.write("Pick a store and the days it runs a promotion; the gradient boosting model forecasts the "
             "6 weeks after the last day in the data.")
    model, stats, trained_on = load_forecaster()
    train, store = load_history()
    c1, c2, c3 = st.columns(3)
    store_id = c1.selectbox("Store ", sorted(store["Store"]), key="plan_store")
    promo_weeks = c2.multiselect("Promotion weeks (1-6)", list(range(1, 7)), default=[1, 3, 5])
    sunday_open = c3.checkbox("Open on Sundays", value=bool(
        train[(train["Store"] == store_id) & (train["DayOfWeek"] == 7)]["Open"].mean() > 0.5))

    last = train["Date"].max()
    dates = pd.date_range(last + pd.Timedelta(days=1), periods=42, freq="D")
    week_no = (np.arange(42) // 7) + 1
    future = pd.DataFrame({
        "Store": store_id, "Date": dates, "DayOfWeek": dates.dayofweek + 1, "Sales": np.nan,
        "Customers": np.nan, "StateHoliday": "0", "SchoolHoliday": 0,
    })
    future["Open"] = np.where((future["DayOfWeek"] == 7) & (not sunday_open), 0, 1)
    future["Promo"] = np.where(np.isin(week_no, promo_weeks) & (future["DayOfWeek"] <= 5), 1, 0)
    hist = train[train["Store"] == store_id]
    full = add_closure_features(merge_store(pd.concat([hist, future], ignore_index=True), store))
    fut = build_features(full[full["Date"] > last], stats)
    fut["Forecast"] = np.where(fut["Open"] == 1, model.predict(fut), 0.0)

    m1, m2, m3 = st.columns(3)
    m1.metric("Forecast sales, 6 weeks", f"EUR {fut['Forecast'].sum():,.0f}")
    m2.metric("Average open day", f"EUR {fut.loc[fut['Open'] == 1, 'Forecast'].mean():,.0f}")
    m3.metric("Promotion days", int(fut["Promo"].sum()))
    recent = hist[hist["Date"] > last - pd.Timedelta(days=56)][["Date", "Sales"]].rename(columns={"Sales": "Actual"})
    plot = pd.concat([recent, fut[["Date", "Forecast"]]]).set_index("Date")
    st.line_chart(plot, color=["#191919", "#257de0"])
    st.caption(f"Model trained on {trained_on}. Assumes no public or school holidays in the period.")
    st.dataframe(fut[["Date", "DayOfWeek", "Open", "Promo", "Forecast"]].round({"Forecast": 0}), width="stretch")
