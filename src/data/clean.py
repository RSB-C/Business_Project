"""Cleaning rules, each one motivated by a validation finding."""
from __future__ import annotations

import numpy as np
import pandas as pd

# Stores with no competitor recorded are treated as having a very distant competitor.
NO_COMPETITOR_DISTANCE = 100_000.0


def clean_train(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["StateHoliday"] = df["StateHoliday"].astype(str).replace({"0.0": "0", "<NA>": "0", "nan": "0"})
    df["Open"] = df["Open"].fillna(1).astype("int8")
    df = df.drop_duplicates(subset=["Store", "Date"])
    return df.sort_values(["Store", "Date"]).reset_index(drop=True)


def filter_for_training(df: pd.DataFrame) -> pd.DataFrame:
    """Keep only open days with positive sales.

    Closed days have zero sales by definition (no model needed) and the Kaggle
    metric ignores zero-sales days. Open days with zero sales are recording errors.
    """
    return df[(df["Open"] == 1) & (df["Sales"] > 0)].reset_index(drop=True)


def clean_store(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["HasCompetitor"] = df["CompetitionDistance"].notna().astype("int8")
    df["CompetitionDistance"] = df["CompetitionDistance"].fillna(NO_COMPETITOR_DISTANCE)
    # Unknown opening date -> assume the competitor was already there (0 = long ago).
    df["CompetitionOpenSinceMonth"] = df["CompetitionOpenSinceMonth"].fillna(0).astype(int)
    df["CompetitionOpenSinceYear"] = df["CompetitionOpenSinceYear"].fillna(0).astype(int)
    not_promo2 = df["Promo2"] == 0
    df.loc[not_promo2, ["Promo2SinceWeek", "Promo2SinceYear"]] = np.nan
    df.loc[not_promo2, "PromoInterval"] = ""
    df["Promo2SinceWeek"] = df["Promo2SinceWeek"].fillna(0).astype(int)
    df["Promo2SinceYear"] = df["Promo2SinceYear"].fillna(0).astype(int)
    df["PromoInterval"] = df["PromoInterval"].fillna("")
    return df


def merge_store(sales: pd.DataFrame, store: pd.DataFrame) -> pd.DataFrame:
    return sales.merge(store, on="Store", how="left", validate="many_to_one")
