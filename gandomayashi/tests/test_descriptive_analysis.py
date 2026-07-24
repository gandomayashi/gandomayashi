"""Tests for src/descriptive_analysis.py"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.descriptive_analysis import build_descriptive_report, describe_one_column, describe_ratings


def test_describe_one_column_computes_expected_stats():
    series = pd.Series([1, 2, 3, 4, 5, 4, 5, 5])
    result = describe_one_column(series)

    assert result["n_valid"] == 8
    assert result["n_missing"] == 0
    assert result["mean"] == round(series.mean(), 3)
    assert result["min"] == 1
    assert result["max"] == 5
    assert result["pct_high"] > 0


def test_describe_one_column_handles_all_missing():
    series = pd.Series([np.nan, np.nan, np.nan])
    result = describe_one_column(series)
    assert result["n_valid"] == 0
    assert result["n_missing"] == 3
    assert np.isnan(result["mean"])


def test_describe_ratings_overall_market():
    df = pd.DataFrame({"seat_comfort": [3, 4, 5, None]})
    result = describe_ratings(df, ["seat_comfort"])
    assert len(result) == 1
    assert result.iloc[0]["group"] == "کل بازار"
    assert result.iloc[0]["n_valid"] == 3


def test_describe_ratings_grouped_by_airline():
    df = pd.DataFrame({
        "airline_name": ["A", "A", "B"],
        "seat_comfort": [4, 5, 2],
    })
    result = describe_ratings(df, ["seat_comfort"], ["airline_name"])
    assert set(result["airline_name"]) == {"A", "B"}
    assert result[result["airline_name"] == "A"]["n_valid"].iloc[0] == 2


def test_build_descriptive_report_produces_all_levels():
    df = pd.DataFrame({
        "airline_name": ["A", "A", "B", "B"],
        "type_of_traveller": ["Business", "Solo Leisure", "Business", "Solo Leisure"],
        "seat_type": ["Economy Class"] * 4,
        "flight_year": [2024, 2024, 2023, 2023],
        "flight_year_quarter": pd.PeriodIndex(["2024Q1", "2024Q1", "2023Q4", "2023Q4"], freq="Q"),
        "seat_comfort": [4, 5, 2, 3],
    })
    report = build_descriptive_report(df)
    for level in ("market", "by_airline", "by_traveller_type", "by_seat_type", "by_year", "by_quarter"):
        assert level in report
        assert not report[level].empty
