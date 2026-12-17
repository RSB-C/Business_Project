import json

import numpy as np
import pandas as pd

from src.data.clean import clean_store, clean_train, filter_for_training, merge_store
from src.evaluation.metrics import all_metrics, paired_bootstrap_rmspe, rmspe
from src.features.build import (FEATURES, add_closure_features, build_features, fit_store_stats,
                                time_split)
from src.models.models import BaselineModel, build_models
from src.pipeline import run


def _prepared(synthetic, weeks=6):
    train, store = synthetic
    full = add_closure_features(merge_store(clean_train(train), clean_store(store)))
    return time_split(full, weeks)


def test_time_split_has_no_overlap(synthetic):
    tr, ho, cutoff = _prepared(synthetic)
    assert tr["Date"].max() <= cutoff < ho["Date"].min()
    assert ho["Date"].nunique() == 42


def test_store_stats_use_training_period_only(synthetic):
    tr, ho, _ = _prepared(synthetic)
    stats = fit_store_stats(tr)
    ho_shifted = ho.copy()
    ho_shifted["Sales"] *= 100  # if hold-out sales leaked into the stats, they would change
    stats_again = fit_store_stats(tr)
    pd.testing.assert_frame_equal(stats["store"], stats_again["store"])
    feats = build_features(filter_for_training(ho_shifted), stats)
    assert feats["StoreMeanLogSales"].max() < np.log1p(ho["Sales"].max())


def test_features_complete_and_without_customers(synthetic):
    tr, ho, _ = _prepared(synthetic)
    feats = build_features(filter_for_training(ho), fit_store_stats(tr))
    assert "Customers" not in FEATURES
    assert feats[FEATURES].notna().all().all()


def test_closure_features(synthetic):
    tr, _, _ = _prepared(synthetic)
    s = tr[tr["Store"] == 1].set_index("Date")
    assert s.loc["2014-12-25", "DaysSinceClosed"] == 0
    assert s.loc["2014-12-24", "DaysUntilClosed"] == 1


def test_rmspe_known_values():
    assert rmspe([100, 200], [100, 200]) == 0
    assert np.isclose(rmspe([100, 100], [110, 90]), 0.1)
    assert np.isclose(rmspe([0, 100], [50, 110]), 0.1)  # zero-sales rows ignored


def test_baseline_predicts_group_median():
    df = pd.DataFrame({"Store": [1, 1, 1, 2], "DayOfWeek": [1, 1, 1, 1], "Promo": [0, 0, 0, 0]})
    model = BaselineModel().fit(df, pd.Series([10.0, 20.0, 30.0, 5.0]))
    new = pd.DataFrame({"Store": [1, 2, 3], "DayOfWeek": [1, 1, 1], "Promo": [0, 0, 1]})
    np.testing.assert_allclose(model.predict(new), [20.0, 5.0, 15.0])


def test_models_beat_naive_mean(synthetic, config):
    tr, ho, _ = _prepared(synthetic)
    stats = fit_store_stats(tr)
    tr_f, ho_f = build_features(filter_for_training(tr), stats), build_features(filter_for_training(ho), stats)
    naive = rmspe(ho_f["Sales"], np.full(len(ho_f), tr_f["Sales"].mean()))
    for model in build_models(config).values():
        pred = model.fit(tr_f, tr_f["Sales"]).predict(ho_f)
        assert rmspe(ho_f["Sales"], pred) < naive
    m = all_metrics(ho_f["Sales"], ho_f["Sales"])
    assert m["RMSPE"] == 0 and m["Within10pct"] == 1


def test_bootstrap_detects_clear_improvement():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"Store": np.repeat(np.arange(50), 20), "Sales": rng.uniform(1000, 2000, 1000)})
    df["good"] = df["Sales"] * rng.normal(1, 0.02, 1000)
    df["bad"] = df["Sales"] * rng.normal(1, 0.2, 1000)
    res = paired_bootstrap_rmspe(df, "bad", "good", n=200)
    assert res["ci_low"] > 0


def test_pipeline_end_to_end(synthetic, config, tmp_path):
    train, store = synthetic
    results = run(config, train_raw=train, store_raw=store, make_figures=True)
    assert set(results["metrics"]) == {"Baseline", "Ridge", "Gradient boosting"}
    saved = json.loads((tmp_path / "models" / "metrics.json").read_text())
    assert saved["best_model"] == results["best_model"]
    assert (tmp_path / "models" / "gradient_boosting.joblib").exists()
    assert (tmp_path / "models" / "figures" / "model_comparison.png").exists()
