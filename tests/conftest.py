"""Shared pytest fixtures. Run all tests from the project root with:  pytest -q"""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import data_loader, preprocessing as pp  # noqa: E402


@pytest.fixture(scope="session")
def dropout_df():
    df, _ = pp.clean_dropout(data_loader.load_dropout_raw())
    return df


@pytest.fixture(scope="session")
def performance_df():
    df, _ = pp.clean_performance(data_loader.load_performance_raw("both"))
    return df


@pytest.fixture()
def tmp_db(tmp_path):
    return tmp_path / "test.db"
