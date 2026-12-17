"""Feature engineering.

Every feature is something a store manager knows before the forecast day:
the calendar, planned promotions, planned opening days, store attributes and
statistics of the store's *past* sales. Customers is excluded because it is
only known after the day is over.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

MONTH_ABBR = {1: "Jan", 2: "Feb", 3: "Mar", 4: "Apr", 5: "May", 6: "Jun", 7: "Jul",
              8: "Aug", 9: "Sept", 10: "Oct", 11: "Nov", 12: "Dec"}
STATE_HOLIDAY_CODES = {"0": 0, "a": 1, "b": 2, "c": 3}
STORE_TYPE_CODES = {"a": 0, "b": 1, "c": 2, "d": 3}
ASSORTMENT_CODES = {"a": 0, "b": 1, "c": 2}

NUMERIC_FEATURES = [
    "Promo", "SchoolHoliday", "Year", "Day", "WeekOfYear", "DayOfYear",
    "LogCompetitionDistance", "HasCompetitor", "CompetitionOpenMonths",
    "Promo2", "Promo2Weeks", "IsPromo2Month",
    "DaysSinceClosed", "DaysUntilClosed",
    "StoreMeanLogSales", "StoreDowMeanLogSales", "StorePromoUplift", "StoreSalesStd",
]
CATEGORICAL_FEATURES = ["DayOfWeek", "Month", "StoreTypeCode", "AssortmentCode", "StateHolidayCode"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def time_split(df: pd.DataFrame, holdout_weeks: int) -> tuple[pd.DataFrame, pd.DataFrame, pd.Timestamp]:
    """Split by date: everything in the last `holdout_weeks` weeks is the hold-out set."""
    cutoff = df["Date"].max() - pd.Timedelta(weeks=holdout_weeks)
    return df[df["Date"] <= cutoff].copy(), df[df["Date"] > cutoff].copy(), cutoff


def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    d = df["Date"].dt
    df["Year"] = d.year
    df["Month"] = d.month
    df["Day"] = d.day
    df["WeekOfYear"] = d.isocalendar().week.astype(int).values
    df["DayOfYear"] = d.dayofyear
    return df


def add_store_features(df: pd.DataFrame) -> pd.DataFrame:
    df["StoreTypeCode"] = df["StoreType"].map(STORE_TYPE_CODES)
    df["AssortmentCode"] = df["Assortment"].map(ASSORTMENT_CODES)
    df["StateHolidayCode"] = df["StateHoliday"].astype(str).map(STATE_HOLIDAY_CODES).fillna(0).astype(int)
    df["LogCompetitionDistance"] = np.log1p(df["CompetitionDistance"])

    # Months since the nearest competitor opened (0 if it opens later or the date is unknown).
    known = df["CompetitionOpenSinceYear"] > 0
    months = 12 * (df["Year"] - df["CompetitionOpenSinceYear"]) + (df["Month"] - df["CompetitionOpenSinceMonth"])
    df["CompetitionOpenMonths"] = np.where(known, months.clip(lower=0, upper=120), 120)

    # Promo2: continuing promotion; weeks since the store joined and whether this month restarts it.
    joined = df["Promo2"] == 1
    weeks = 52 * (df["Year"] - df["Promo2SinceYear"]) + (df["WeekOfYear"] - df["Promo2SinceWeek"])
    df["Promo2Weeks"] = np.where(joined, weeks.clip(lower=0, upper=260), 0)
    month_name = df["Month"].map(MONTH_ABBR)
    in_interval = [m in str(iv).split(",") for m, iv in zip(month_name, df["PromoInterval"])]
    df["IsPromo2Month"] = (joined & np.array(in_interval) & (df["Promo2Weeks"] > 0)).astype(int)
    return df


def add_closure_features(df: pd.DataFrame, cap: int = 30) -> pd.DataFrame:
    """Days since the store was last closed and until it next closes (capped).

    Sales spike before and after closures (e.g. around public holidays). Opening
    days are planned, so they are known at forecast time. Must be computed on the
    full calendar, before closed days are filtered out.
    """
    df = df.sort_values(["Store", "Date"]).copy()
    day_num = (df["Date"] - pd.Timestamp("2000-01-01")).dt.days
    closed_day = day_num.where(df["Open"] == 0)
    last_closed = closed_day.groupby(df["Store"]).ffill()
    next_closed = closed_day.groupby(df["Store"]).bfill()
    df["DaysSinceClosed"] = (day_num - last_closed).fillna(cap).clip(upper=cap).astype(int)
    df["DaysUntilClosed"] = (next_closed - day_num).fillna(cap).clip(upper=cap).astype(int)
    return df


def fit_store_stats(train: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Per-store statistics learned from the training period only (no leakage)."""
    t = train[(train["Open"] == 1) & (train["Sales"] > 0)].assign(LogSales=lambda x: np.log1p(x["Sales"]))
    by_store = t.groupby("Store")["LogSales"].agg(StoreMeanLogSales="mean", StoreSalesStd="std").reset_index()
    by_dow = (t.groupby(["Store", "DayOfWeek"])["LogSales"].mean()
              .rename("StoreDowMeanLogSales").reset_index())
    promo = t.groupby(["Store", "Promo"])["LogSales"].mean().unstack()
    uplift = (promo.get(1) - promo.get(0)).rename("StorePromoUplift").reset_index()
    return {"store": by_store, "dow": by_dow, "uplift": uplift}


def apply_store_stats(df: pd.DataFrame, stats: dict[str, pd.DataFrame]) -> pd.DataFrame:
    df = df.merge(stats["store"], on="Store", how="left")
    df = df.merge(stats["dow"], on=["Store", "DayOfWeek"], how="left")
    df = df.merge(stats["uplift"], on="Store", how="left")
    df["StoreDowMeanLogSales"] = df["StoreDowMeanLogSales"].fillna(df["StoreMeanLogSales"])
    df["StorePromoUplift"] = df["StorePromoUplift"].fillna(stats["uplift"]["StorePromoUplift"].median())
    df["StoreSalesStd"] = df["StoreSalesStd"].fillna(stats["store"]["StoreSalesStd"].median())
    return df


def build_features(df: pd.DataFrame, stats: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Full feature table for rows that already carry store columns and closure features."""
    df = add_calendar_features(df.copy())
    df = add_store_features(df)
    return apply_store_stats(df, stats)
