"""Tests for src/data_validator.py"""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data_validator import coerce_rating_to_numeric, validate_ratings


def test_coerce_rating_to_numeric_converts_na_like_text():
    series = pd.Series(["3", "N/A", "none", "-", "5"])
    result = coerce_rating_to_numeric(series)
    assert result.iloc[0] == 3.0
    assert pd.isna(result.iloc[1])
    assert pd.isna(result.iloc[2])
    assert pd.isna(result.iloc[3])
    assert result.iloc[4] == 5.0


def test_validate_ratings_flags_out_of_range_and_non_numeric():
    df = pd.DataFrame({
        "review_id": ["r1", "r2", "r3", "r4"],
        "airline_name": ["A"] * 4,
        "seat_comfort": [3, 7, 0, "bad"],
        "cabin_staff_service": [5, 5, 5, 5],
    })
    validated_df, invalid_df = validate_ratings(df)

    # ردیف اول (۳) معتبر می‌ماند
    assert validated_df.loc[0, "seat_comfort"] == 3

    # ۷ (خارج از بازه)، ۰ (خارج از بازه)، «bad» (غیرعددی) باید NaN شوند
    assert pd.isna(validated_df.loc[1, "seat_comfort"])
    assert pd.isna(validated_df.loc[2, "seat_comfort"])
    assert pd.isna(validated_df.loc[3, "seat_comfort"])

    assert len(invalid_df) == 3
    assert set(invalid_df["review_id"]) == {"r2", "r3", "r4"}


def test_validate_ratings_computes_valid_rating_count():
    df = pd.DataFrame({
        "review_id": ["r1"],
        "airline_name": ["A"],
        "seat_comfort": [4],
        "cabin_staff_service": [None],
        "food_and_beverages": [3],
    })
    validated_df, _ = validate_ratings(df)
    assert validated_df.loc[0, "valid_rating_count"] == 2


def test_validate_ratings_handles_missing_rating_columns_gracefully():
    df = pd.DataFrame({"review_id": ["r1"], "airline_name": ["A"], "comment": ["ok"]})
    validated_df, invalid_df = validate_ratings(df)
    assert validated_df.loc[0, "valid_rating_count"] == 0
    assert invalid_df.empty
