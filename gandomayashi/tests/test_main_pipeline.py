"""End-to-end integration test for main.py: runs the full pipeline on a small
synthetic multi-airline dataset and checks that every expected output file
is produced with sensible structure. This is the test that catches wiring
bugs between stages that unit tests on individual modules can't see (e.g.
a parquet round-trip silently turning list-typed columns into numpy arrays).
"""

import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import main as main_module
from src import config as config_module


@pytest.fixture()
def synthetic_input_dir(tmp_path):
    rng = np.random.default_rng(1)
    input_dir = tmp_path / "raw"
    input_dir.mkdir()

    templates = {
        "positive": [
            "The cabin crew were friendly and the seat was very comfortable.",
            "Great flight, on time departure and excellent food.",
        ],
        "negative": [
            "The flight was delayed for hours and the staff was rude.",
            "Terrible food and the seat was cramped.",
        ],
    }

    def make_airline(name: str, n: int, base_rating: float) -> pd.DataFrame:
        comments, ratings = [], []
        for _ in range(n):
            is_positive = rng.random() < 0.6
            comments.append(rng.choice(templates["positive" if is_positive else "negative"]))
            ratings.append(np.clip(round(rng.normal(base_rating + (0.7 if is_positive else -0.7), 0.5)), 1, 5))

        return pd.DataFrame({
            "comment": comments,
            "seat_comfort": ratings,
            "cabin_staff_service": ratings,
            "food_and_beverages": ratings,
            "type_of_traveller": rng.choice(["Solo Leisure", "Business"], n),
            "seat_type": rng.choice(["Economy Class", "Business Class"], n),
            "date_flown": rng.choice(pd.date_range("2023-01-01", "2024-01-01", freq="MS"), n),
            "overall_rating": rng.integers(1, 11, n),
        })

    make_airline("Test Air A", 40, 3.5).to_excel(input_dir / "test_air_a_reviews.xlsx", index=False)
    make_airline("Test Air B", 35, 2.5).to_excel(input_dir / "test_air_b_reviews.xlsx", index=False)

    return input_dir


def test_run_all_produces_expected_outputs(synthetic_input_dir, tmp_path, monkeypatch):
    output_dir = tmp_path / "outputs"
    interim_dir = tmp_path / "interim"
    processed_dir = tmp_path / "processed"

    monkeypatch.setattr(main_module, "_INTERIM_DIR", interim_dir)
    monkeypatch.setattr(main_module, "_PROCESSED_DIR", processed_dir)

    args = SimpleNamespace(
        input_dir=str(synthetic_input_dir),
        output_dir=str(output_dir),
        sample_size=None,
        airlines=None,
        start_date=None,
        end_date=None,
        iranian_airline="Test Air A",
    )

    main_module.run_all(args)

    assert (output_dir / "airline_competitor_analysis.xlsx").exists()
    assert (output_dir / "reports" / "executive_report.html").exists()
    assert (processed_dir / "cleaned_reviews.parquet").exists()
    assert (processed_dir / "cleaned_reviews.csv").exists()

    workbook = pd.ExcelFile(output_dir / "airline_competitor_analysis.xlsx")
    for expected_sheet in ("Airline_Ranking", "Aspect_Summary", "SWOT", "Model_Importance"):
        assert expected_sheet in workbook.sheet_names

    ranking_df = workbook.parse("Airline_Ranking")
    assert set(ranking_df["airline_name"]) == {"Test Air A", "Test Air B"}
    assert ranking_df.iloc[0]["airline_name"] == "Test Air A"  # امتیاز پایه‌ی بالاتر باید رتبه‌ی اول را بگیرد

    cleaned_df = pd.read_parquet(processed_dir / "cleaned_reviews.parquet")
    assert isinstance(cleaned_df["comment_tokens"].iloc[0], (list, np.ndarray))  # ستون لیستی سالم مانده


def test_run_all_empty_input_dir_does_not_crash(tmp_path, monkeypatch, capsys):
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()

    monkeypatch.setattr(main_module, "_INTERIM_DIR", tmp_path / "interim")
    monkeypatch.setattr(main_module, "_PROCESSED_DIR", tmp_path / "processed")

    args = SimpleNamespace(
        input_dir=str(empty_dir), output_dir=str(tmp_path / "outputs"), sample_size=None,
        airlines=None, start_date=None, end_date=None, iranian_airline="",
    )
    main_module.run_all(args)

    captured = capsys.readouterr()
    assert "هیچ داده‌ای" in captured.out
