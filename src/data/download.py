"""Download the Rossmann competition files from Kaggle into data/raw.

Needs a Kaggle account that has accepted the competition rules at
https://www.kaggle.com/competitions/rossmann-store-sales/rules and Kaggle
credentials (~/.kaggle/kaggle.json or KAGGLE_USERNAME / KAGGLE_KEY).

Usage:  python -m src.data.download
"""
from __future__ import annotations

import shutil
from pathlib import Path

from src.config import load_config, resolve


def download(config: dict | None = None) -> Path:
    config = config or load_config()
    import kagglehub  # imported here so the rest of the project works without it

    raw_dir = resolve(config["data"]["raw_dir"])
    raw_dir.mkdir(parents=True, exist_ok=True)

    path = Path(kagglehub.competition_download(config["data"]["kaggle_competition"]))
    print("Path to competition files:", path)

    for csv in path.rglob("*.csv"):
        shutil.copy(csv, raw_dir / csv.name)
        print(f"copied {csv.name} -> {raw_dir}")
    return raw_dir


if __name__ == "__main__":
    download()
