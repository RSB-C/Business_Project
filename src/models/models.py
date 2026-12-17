"""The three forecasting models, behind one fit/predict interface.

All models take a feature DataFrame and return predicted Sales in euros.
"""
from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.features.build import CATEGORICAL_FEATURES, FEATURES, NUMERIC_FEATURES


class BaselineModel:
    """Seasonal-naive baseline: the historical median sales of the same store,
    on the same weekday, with the same promotion status."""

    name = "Baseline (store x weekday x promo median)"

    def __init__(self, group_by=("Store", "DayOfWeek", "Promo"), statistic="median"):
        self.group_by = list(group_by)
        self.statistic = statistic

    def fit(self, df: pd.DataFrame, y: pd.Series) -> "BaselineModel":
        data = df[self.group_by].assign(y=y.values)
        self.table_ = data.groupby(self.group_by)["y"].agg(self.statistic).rename("pred").reset_index()
        self.store_fallback_ = data.groupby("Store")["y"].agg(self.statistic).rename("store_pred").reset_index()
        self.global_ = float(data["y"].agg(self.statistic))
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        out = df[self.group_by].merge(self.table_, on=self.group_by, how="left")
        out = out.merge(self.store_fallback_, on="Store", how="left")
        return out["pred"].fillna(out["store_pred"]).fillna(self.global_).to_numpy()


class LogTargetModel:
    """Wraps a scikit-learn regressor trained on log1p(Sales)."""

    def __init__(self, name: str, estimator, features=FEATURES, log_target: bool = True):
        self.name = name
        self.estimator = estimator
        self.features = list(features)
        self.log_target = log_target

    def fit(self, df: pd.DataFrame, y: pd.Series) -> "LogTargetModel":
        target = np.log1p(y) if self.log_target else y
        self.estimator.fit(df[self.features], target)
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        pred = self.estimator.predict(df[self.features])
        return np.clip(np.expm1(pred) if self.log_target else pred, 0, None)


def make_ridge(alpha: float = 1.0, log_target: bool = True) -> LogTargetModel:
    pre = ColumnTransformer([
        ("num", StandardScaler(), NUMERIC_FEATURES),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
    ])
    return LogTargetModel("Ridge regression", Pipeline([("pre", pre), ("ridge", Ridge(alpha=alpha))]),
                          log_target=log_target)


def make_gradient_boosting(params: dict, seed: int = 42, log_target: bool = True) -> LogTargetModel:
    cat_mask = [f in CATEGORICAL_FEATURES for f in FEATURES]
    est = HistGradientBoostingRegressor(categorical_features=cat_mask, random_state=seed, **params)
    return LogTargetModel("Gradient boosting (HistGBM)", est, log_target=log_target)


def build_models(config: dict) -> dict[str, object]:
    m = config["models"]
    log_target = config["features"]["log_target"]
    seed = config["project"]["random_seed"]
    return {
        "baseline": BaselineModel(**m["baseline"]),
        "ridge": make_ridge(log_target=log_target, **m["ridge"]),
        "gradient_boosting": make_gradient_boosting(m["gradient_boosting"], seed=seed, log_target=log_target),
    }


def save_model(model, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)


def load_model(path: Path):
    return joblib.load(path)
