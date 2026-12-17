"""Small synthetic data in the exact Rossmann schema, so tests run without the Kaggle files."""
from __future__ import annotations

import copy

import numpy as np
import pandas as pd
import pytest

from src.config import load_config


def make_synthetic(n_stores: int = 12, start: str = "2014-01-01", end: str = "2015-07-31", seed: int = 0):
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start, end, freq="D")
    store = pd.DataFrame({
        "Store": np.arange(1, n_stores + 1),
        "StoreType": rng.choice(list("abcd"), n_stores),
        "Assortment": rng.choice(list("abc"), n_stores),
        "CompetitionDistance": rng.uniform(50, 20000, n_stores).round(),
        "CompetitionOpenSinceMonth": rng.integers(1, 13, n_stores).astype(float),
        "CompetitionOpenSinceYear": rng.integers(2005, 2015, n_stores).astype(float),
        "Promo2": rng.integers(0, 2, n_stores),
    })
    store.loc[0, ["CompetitionDistance", "CompetitionOpenSinceMonth", "CompetitionOpenSinceYear"]] = np.nan
    store["Promo2SinceWeek"] = np.where(store["Promo2"] == 1, rng.integers(1, 50, n_stores), np.nan)
    store["Promo2SinceYear"] = np.where(store["Promo2"] == 1, rng.integers(2009, 2015, n_stores), np.nan)
    store["PromoInterval"] = np.where(store["Promo2"] == 1, "Jan,Apr,Jul,Oct", None)

    rows = []
    level = rng.uniform(4000, 9000, n_stores)
    for i, s in enumerate(store["Store"]):
        dow = dates.dayofweek + 1
        promo = ((dates.isocalendar().week.to_numpy() % 2 == 0) & (dow <= 5)).astype(int)
        open_ = (dow != 7).astype(int)
        holiday = np.where((dates.month == 12) & (dates.day == 25), "c", "0")
        open_[holiday != "0"] = 0
        sales = level[i] * (1 + 0.25 * promo) * (1 + 0.1 * (dow == 1)) * rng.lognormal(0, 0.08, len(dates))
        sales = np.where(open_ == 1, sales.round(), 0)
        rows.append(pd.DataFrame({
            "Store": s, "DayOfWeek": dow, "Date": dates, "Sales": sales,
            "Customers": (sales / 9).round(), "Open": open_, "Promo": promo,
            "StateHoliday": holiday, "SchoolHoliday": (dates.month == 8).astype(int),
        }))
    train = pd.concat(rows, ignore_index=True)
    train = train.astype({"Store": "int32", "DayOfWeek": "int8", "Sales": "float64", "Customers": "float64",
                          "Open": "float64", "Promo": "int8", "StateHoliday": "string", "SchoolHoliday": "int8"})
    return train, store


@pytest.fixture
def synthetic():
    return make_synthetic()


@pytest.fixture
def config(tmp_path):
    cfg = copy.deepcopy(load_config())
    cfg["data"]["processed_dir"] = str(tmp_path / "processed")
    cfg["output"]["models_dir"] = str(tmp_path / "models")
    cfg["output"]["figures_dir"] = str(tmp_path / "models" / "figures")
    cfg["output"]["metrics_file"] = str(tmp_path / "models" / "metrics.json")
    cfg["output"]["predictions_file"] = str(tmp_path / "processed" / "preds.csv")
    cfg["models"]["gradient_boosting"]["max_iter"] = 50
    cfg["evaluation"]["bootstrap_samples"] = 50
    return cfg
