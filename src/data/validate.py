"""Data validation: check the raw files against what the pipeline expects.

Hard errors (missing columns, impossible values) raise; soft issues (gaps
in the calendar, closed days with sales) are recorded in a report so they
can be handled in cleaning and discussed in the analysis.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

TRAIN_COLUMNS = ["Store", "DayOfWeek", "Date", "Sales", "Customers", "Open", "Promo",
                 "StateHoliday", "SchoolHoliday"]
STORE_COLUMNS = ["Store", "StoreType", "Assortment", "CompetitionDistance",
                 "CompetitionOpenSinceMonth", "CompetitionOpenSinceYear", "Promo2",
                 "Promo2SinceWeek", "Promo2SinceYear", "PromoInterval"]


class DataValidationError(ValueError):
    pass


@dataclass
class ValidationReport:
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    stats: dict = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return not self.errors

    def to_dict(self) -> dict:
        return {"ok": self.ok, "errors": self.errors, "warnings": self.warnings, "stats": self.stats}


def _missing(df: pd.DataFrame, cols: list[str]) -> list[str]:
    return [c for c in cols if c not in df.columns]


def validate_train(df: pd.DataFrame, report: ValidationReport | None = None) -> ValidationReport:
    r = report or ValidationReport()
    missing = _missing(df, TRAIN_COLUMNS)
    if missing:
        r.errors.append(f"train is missing columns {missing}")
        return r

    r.stats["train_rows"] = int(len(df))
    r.stats["stores"] = int(df["Store"].nunique())
    r.stats["date_min"] = str(df["Date"].min().date())
    r.stats["date_max"] = str(df["Date"].max().date())

    if df[["Store", "Date"]].duplicated().any():
        r.errors.append(f"{int(df[['Store', 'Date']].duplicated().sum())} duplicate Store/Date rows")
    if (df["Sales"] < 0).any():
        r.errors.append("negative Sales values")
    if not df["DayOfWeek"].between(1, 7).all():
        r.errors.append("DayOfWeek outside 1..7")
    if not df["DayOfWeek"].eq(df["Date"].dt.dayofweek + 1).all():
        r.errors.append("DayOfWeek does not match Date")
    for col in ("Open", "Promo", "SchoolHoliday"):
        bad = ~df[col].dropna().isin([0, 1])
        if bad.any():
            r.errors.append(f"{col} has values other than 0/1")
    allowed_holidays = {"0", "a", "b", "c"}
    unknown = set(df["StateHoliday"].dropna().astype(str).unique()) - allowed_holidays
    if unknown:
        r.errors.append(f"unknown StateHoliday codes {sorted(unknown)}")

    # Soft issues
    nulls = df[TRAIN_COLUMNS].isna().sum()
    if nulls.any():
        r.warnings.append(f"null values: {nulls[nulls > 0].to_dict()}")
    closed_with_sales = int(((df["Open"] == 0) & (df["Sales"] > 0)).sum())
    if closed_with_sales:
        r.warnings.append(f"{closed_with_sales} closed days with Sales > 0")
    open_zero = int(((df["Open"] == 1) & (df["Sales"] == 0)).sum())
    r.stats["open_days_with_zero_sales"] = open_zero
    if open_zero:
        r.warnings.append(f"{open_zero} open days with zero sales (likely data errors)")

    full_days = df["Date"].nunique()
    days_per_store = df.groupby("Store")["Date"].nunique()
    gappy = days_per_store[days_per_store < full_days]
    r.stats["stores_with_calendar_gaps"] = int(len(gappy))
    if len(gappy):
        r.warnings.append(
            f"{len(gappy)} stores have fewer than {full_days} days of history "
            f"(min {int(gappy.min())} days)"
        )
    return r


def validate_store(df: pd.DataFrame, report: ValidationReport | None = None) -> ValidationReport:
    r = report or ValidationReport()
    missing = _missing(df, STORE_COLUMNS)
    if missing:
        r.errors.append(f"store is missing columns {missing}")
        return r
    r.stats["store_rows"] = int(len(df))
    if df["Store"].duplicated().any():
        r.errors.append("duplicate Store ids in store.csv")
    if not df["StoreType"].isin(list("abcd")).all():
        r.errors.append("unknown StoreType")
    if not df["Assortment"].isin(list("abc")).all():
        r.errors.append("unknown Assortment")
    if (df["CompetitionDistance"].dropna() < 0).any():
        r.errors.append("negative CompetitionDistance")
    nulls = df.isna().sum()
    if nulls.any():
        r.warnings.append(f"store nulls: {nulls[nulls > 0].to_dict()}")
    # Promo2 fields should be empty exactly when the store is not in Promo2
    inconsistent = int(((df["Promo2"] == 0) & df["Promo2SinceWeek"].notna()).sum())
    if inconsistent:
        r.warnings.append(f"{inconsistent} stores have Promo2 dates but Promo2 == 0")
    return r


def validate(train: pd.DataFrame, store: pd.DataFrame, raise_on_error: bool = True) -> ValidationReport:
    report = ValidationReport()
    validate_train(train, report)
    validate_store(store, report)
    if report.ok:
        orphan = set(train["Store"]) - set(store["Store"])
        if orphan:
            report.errors.append(f"{len(orphan)} stores in train missing from store.csv")
    if raise_on_error and not report.ok:
        raise DataValidationError("; ".join(report.errors))
    return report
