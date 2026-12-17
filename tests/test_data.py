import pandas as pd
import pytest

from src.data.clean import NO_COMPETITOR_DISTANCE, clean_store, clean_train, filter_for_training
from src.data.validate import DataValidationError, validate


def test_valid_data_passes(synthetic):
    train, store = synthetic
    report = validate(train, store)
    assert report.ok
    assert report.stats["stores"] == store["Store"].nunique()


def test_missing_column_is_an_error(synthetic):
    train, store = synthetic
    with pytest.raises(DataValidationError, match="missing columns"):
        validate(train.drop(columns="Promo"), store)


def test_negative_sales_is_an_error(synthetic):
    train, store = synthetic
    train.loc[0, "Sales"] = -5
    assert not validate(train, store, raise_on_error=False).ok


def test_duplicates_are_detected(synthetic):
    train, store = synthetic
    report = validate(pd.concat([train, train.head(3)]), store, raise_on_error=False)
    assert any("duplicate" in e for e in report.errors)


def test_wrong_weekday_is_detected(synthetic):
    train, store = synthetic
    train.loc[0, "DayOfWeek"] = (train.loc[0, "DayOfWeek"] % 7) + 1
    assert not validate(train, store, raise_on_error=False).ok


def test_calendar_gaps_are_a_warning(synthetic):
    train, store = synthetic
    gap = (train["Store"] == 2) & (train["Date"].between("2014-07-01", "2014-12-31"))
    report = validate(train[~gap], store)
    assert report.ok and report.stats["stores_with_calendar_gaps"] == 1


def test_clean_train_normalises_state_holiday(synthetic):
    train, _ = synthetic
    train["StateHoliday"] = train["StateHoliday"].astype(object)
    train.loc[:5, "StateHoliday"] = 0  # integer zero, as in the raw Kaggle file
    cleaned = clean_train(train)
    assert set(cleaned["StateHoliday"].unique()) <= {"0", "a", "b", "c"}


def test_filter_keeps_only_open_days_with_sales(synthetic):
    train, _ = synthetic
    kept = filter_for_training(clean_train(train))
    assert (kept["Open"] == 1).all() and (kept["Sales"] > 0).all()


def test_clean_store_fills_missing(synthetic):
    _, store = synthetic
    cleaned = clean_store(store)
    assert cleaned["CompetitionDistance"].notna().all()
    assert cleaned.loc[0, "CompetitionDistance"] == NO_COMPETITOR_DISTANCE
    assert cleaned.loc[0, "HasCompetitor"] == 0
    assert (cleaned.loc[cleaned["Promo2"] == 0, "PromoInterval"] == "").all()
