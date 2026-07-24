"""Tests for src/data_loader.py"""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data_loader import guess_airline_name, load_all_reviews, make_review_id, standardize_columns


def test_standardize_columns_renames_known_aliases():
    df = pd.DataFrame({"Seat Comfort": [1], "Review": ["ok"], "Date Flown": ["2024-01-01"]})
    result = standardize_columns(df)
    assert "seat_comfort" in result.columns
    assert "comment" in result.columns
    assert "date_flown" in result.columns


def test_standardize_columns_deduplicates_after_alias_collision():
    df = pd.DataFrame({"Review": ["first"], "review_text": ["second"]})
    result = standardize_columns(df)
    assert list(result.columns).count("comment") == 1


def test_guess_airline_name_prefers_airline_column():
    df = pd.DataFrame({"airline": ["Emirates", "Emirates"]})
    name = guess_airline_name(Path("some_file_reviews.xlsx"), df)
    assert name == "Emirates"


def test_guess_airline_name_falls_back_to_filename():
    df = pd.DataFrame({"comment": ["ok"]})
    name = guess_airline_name(Path("qeshm_air_reviews.xlsx"), df)
    assert name == "Qeshm Air"


def test_make_review_id_is_deterministic_and_unique_per_text():
    id1 = make_review_id("Qeshm Air", 0, "2024-01-01", "Great flight")
    id2 = make_review_id("Qeshm Air", 0, "2024-01-01", "Great flight")
    id3 = make_review_id("Qeshm Air", 0, "2024-01-01", "Bad flight")
    assert id1 == id2
    assert id1 != id3


def test_load_all_reviews_combines_multiple_files(tmp_path):
    df1 = pd.DataFrame({"comment": ["good flight"], "seat_comfort": [4]})
    df1.to_excel(tmp_path / "airline_a_reviews.xlsx", index=False)

    df2 = pd.DataFrame({"Review": ["bad flight"], "Seat Comfort": [2]})
    df2.to_excel(tmp_path / "airline_b_reviews.xlsx", index=False)

    # فایل موقت اکسل که باید نادیده گرفته شود
    (tmp_path / "~$airline_a_reviews.xlsx").write_bytes(b"lock file")

    combined, load_log = load_all_reviews(tmp_path)

    assert len(combined) == 2
    assert set(combined["airline_name"]) == {"Airline A", "Airline B"}
    assert "review_id" in combined.columns
    assert combined["review_id"].nunique() == 2
    assert (load_log["status"] == "ok").all()


def test_load_all_reviews_skips_corrupted_file_but_keeps_others(tmp_path):
    df1 = pd.DataFrame({"comment": ["good flight"]})
    df1.to_excel(tmp_path / "airline_a_reviews.xlsx", index=False)
    (tmp_path / "broken_reviews.xlsx").write_bytes(b"not a real excel file")

    combined, load_log = load_all_reviews(tmp_path)

    assert len(combined) == 1
    assert (load_log["status"] == "error").sum() == 1
    assert (load_log["status"] == "ok").sum() == 1


def test_load_all_reviews_empty_folder_returns_empty_frames(tmp_path):
    combined, load_log = load_all_reviews(tmp_path)
    assert combined.empty
    assert load_log.empty
