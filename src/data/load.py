"""Read the raw Rossmann CSV files with explicit dtypes."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.config import load_config, resolve

# StateHoliday mixes the integer 0 and the string "0" in the raw file,
# so it is read as a string and normalised in cleaning.
TRAIN_DTYPES = {
    "Store": "int32",
    "DayOfWeek": "int8",
    "Sales": "float64",
    "Customers": "float64",
    "Open": "float64",
    "Promo": "int8",
    "StateHoliday": "string",
    "SchoolHoliday": "int8",
}
TEST_DTYPES = {k: v for k, v in TRAIN_DTYPES.items() if k not in ("Sales", "Customers")}
TEST_DTYPES["Id"] = "int64"


def _raw_path(config: dict, key: str) -> Path:
    path = resolve(config["data"]["raw_dir"]) / config["data"][key]
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run `python -m src.data.download` or copy the Kaggle "
            f"files into {path.parent} (see README)."
        )
    return path


def load_train(config: dict | None = None) -> pd.DataFrame:
    config = config or load_config()
    return pd.read_csv(_raw_path(config, "train_file"), dtype=TRAIN_DTYPES, parse_dates=["Date"])


def load_store(config: dict | None = None) -> pd.DataFrame:
    config = config or load_config()
    return pd.read_csv(_raw_path(config, "store_file"))


def load_test(config: dict | None = None) -> pd.DataFrame:
    config = config or load_config()
    return pd.read_csv(_raw_path(config, "test_file"), dtype=TEST_DTYPES, parse_dates=["Date"])
