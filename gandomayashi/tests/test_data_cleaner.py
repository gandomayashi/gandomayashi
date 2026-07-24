import numpy as np
import pandas as pd
import pytest

from src.config import load_settings
from src.data_cleaner import clean_dataset, parse_flexible_date, standardize_airline_name, standardize_traveller_type


@pytest.fixture
def settings():
    return load_settings()


@pytest.mark.parametrize(
    "value,expected",
    [
        ("January 2024", pd.Timestamp(2024, 1, 1)),
        ("Jan 2024", pd.Timestamp(2024, 1, 1)),
        ("2024-01", pd.Timestamp(2024, 1, 1)),
        ("2024-01-15", pd.Timestamp(2024, 1, 15)),
        ("15 January 2024", pd.Timestamp(2024, 1, 15)),
    ],
)
def test_parse_flexible_date_formats(value, expected):
    assert parse_flexible_date(value) == expected


def test_parse_flexible_date_invalid_returns_none():
    assert parse_flexible_date("not a date") is None
    assert parse_flexible_date(None) is None
    assert parse_flexible_date(np.nan) is None


def test_standardize_traveller_type():
    assert standardize_traveller_type("solo") == "Solo Leisure"
    assert standardize_traveller_type("Business Traveller") == "Business"
    assert standardize_traveller_type("something odd") == "Other / Unknown"
    assert standardize_traveller_type(None) == "Other / Unknown"


def test_standardize_airline_name():
    assert standardize_airline_name("air arabia") == "Air Arabia"
    assert standardize_airline_name("KLM") == "KLM"


def test_clean_dataset_removes_exact_duplicates_and_flags_ratings(settings):
    df = pd.DataFrame(
        {
            "review_id": ["r1", "r2", "r3"],
            "airline_name": ["Test Air", "Test Air", "Test Air"],
            "comment": ["Great flight, loved it!", "Great flight, loved it!", "Terrible experience overall"],
            "seat_comfort": [5, 5, 9],  # 9 is out of range
            "date_flown": ["2024-01-15", "2024-01-15", "not a date"],
            "type_of_traveller": ["Solo Leisure", "Solo Leisure", "Business"],
        }
    )
    result = clean_dataset(df, settings)
    assert len(result.data) == 2  # one exact duplicate removed
    assert result.data["seat_comfort"].isna().sum() == 1  # out-of-range nulled, not dropped
    assert result.data["has_valid_date"].sum() == 1
