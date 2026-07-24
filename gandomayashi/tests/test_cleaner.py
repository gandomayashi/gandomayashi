"""Tests for src/data_cleaner.py"""

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import SEAT_TYPE_MAPPING, TRAVELLER_TYPE_MAPPING
from src.data_cleaner import (
    add_date_derived_columns,
    clean_dataset,
    parse_date_flown,
    standardize_categorical,
    standardize_missing_tokens,
)


def test_standardize_missing_tokens_converts_na_like_strings():
    df = pd.DataFrame({"x": ["N/A", "none", "-", "real value", ""]})
    result = standardize_missing_tokens(df)
    assert result["x"].isna().sum() == 4
    assert result["x"].iloc[3] == "real value"


@pytest.mark.parametrize("raw,expected_date,expected_precision", [
    ("2024-03-15", pd.Timestamp("2024-03-15"), "day"),
    ("January 2024", pd.Timestamp("2024-01-01"), "month"),
    ("Jan 2024", pd.Timestamp("2024-01-01"), "month"),
    ("2024-03", pd.Timestamp("2024-03-01"), "month"),
    ("15 March 2024", pd.Timestamp("2024-03-15"), "day"),
    ("2024", pd.Timestamp("2024-01-01"), "year"),
    ("not a date", pd.NaT, "unknown"),
    ("2024-13-40", pd.NaT, "unknown"),
])
def test_parse_date_flown_handles_multiple_formats(raw, expected_date, expected_precision):
    result = parse_date_flown(pd.Series([raw]))
    if pd.isna(expected_date):
        assert pd.isna(result["date_flown_parsed"].iloc[0])
    else:
        assert result["date_flown_parsed"].iloc[0] == expected_date
    assert result["date_precision"].iloc[0] == expected_precision


def test_add_date_derived_columns_computes_calendar_fields():
    df = pd.DataFrame({"date_flown_parsed": pd.to_datetime([pd.Timestamp("2024-07-15")])})
    result = add_date_derived_columns(df)
    assert result["flight_year"].iloc[0] == 2024
    assert result["flight_month"].iloc[0] == 7
    assert result["flight_quarter"].iloc[0] == 3
    assert str(result["flight_year_month"].iloc[0]) == "2024-07"


def test_standardize_categorical_maps_known_and_flags_unknown():
    series = pd.Series(["solo", "Business Traveller", "something else", None])
    result = standardize_categorical(series, TRAVELLER_TYPE_MAPPING)
    assert result.iloc[0] == "Solo Leisure"
    assert result.iloc[1] == "Business"
    assert result.iloc[2] == "Other / Unknown"
    assert pd.isna(result.iloc[3])


def test_standardize_categorical_seat_type():
    series = pd.Series(["eco", "Business Class", "PremEco"])
    result = standardize_categorical(series, SEAT_TYPE_MAPPING)
    assert result.iloc[0] == "Economy Class"
    assert result.iloc[1] == "Business Class"
    assert result.iloc[2] == "Premium Economy"


def _sample_raw_df() -> pd.DataFrame:
    return pd.DataFrame({
        "review_id": ["a_1", "a_2", "a_3", "a_4"],
        "airline_name": ["Airline A"] * 4,
        "source_file": ["a_reviews.xlsx"] * 4,
        "comment": [
            "The flight was great and on time.",
            "The flight was great and on time.",  # duplicate دقیق
            "N/A",
            None,
        ],
        "seat_comfort": [4, 4, None, None],
        "type_of_traveller": ["Solo Leisure", "Solo Leisure", None, None],
        "seat_type": ["Economy Class", "Economy Class", None, None],
        "date_flown": ["2024-01-15", "2024-01-15", "January 2024", None],
    })


def test_clean_dataset_removes_exact_duplicates_with_logged_reason():
    df = _sample_raw_df()
    cleaned, removal_log = clean_dataset(df)

    assert len(cleaned) < len(df)
    assert not removal_log.empty
    assert "reason" in removal_log.columns
    assert (removal_log["reason"] != "").all()


def test_clean_dataset_creates_comment_original_and_clean_columns():
    df = _sample_raw_df()
    cleaned, _ = clean_dataset(df)
    assert "comment_original" in cleaned.columns
    assert "comment_clean" in cleaned.columns


def test_clean_dataset_creates_quality_flag_columns():
    df = _sample_raw_df()
    cleaned, _ = clean_dataset(df)
    for column in ("is_valid_comment", "is_duplicate_comment", "is_near_duplicate", "has_valid_date", "data_quality_flag"):
        assert column in cleaned.columns


def test_clean_dataset_never_drops_a_row_without_a_reason():
    df = _sample_raw_df()
    original_ids = set(df["review_id"])
    cleaned, removal_log = clean_dataset(df)

    remaining_ids = set(cleaned["review_id"])
    removed_ids = original_ids - remaining_ids
    logged_ids = set(removal_log["review_id"]) if not removal_log.empty else set()

    assert removed_ids.issubset(logged_ids)


def test_clean_dataset_adds_date_derived_columns():
    df = _sample_raw_df()
    cleaned, _ = clean_dataset(df)
    for column in ("date_flown_parsed", "date_precision", "flight_year", "flight_month", "flight_quarter"):
        assert column in cleaned.columns
