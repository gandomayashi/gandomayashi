import pandas as pd

from src.data_loader import derive_airline_name_from_filename, discover_input_files, load_all_airline_files
from pathlib import Path


def test_derive_airline_name_from_filename():
    assert derive_airline_name_from_filename(Path("air_arabia_reviews.csv")) == "Air Arabia"
    assert derive_airline_name_from_filename(Path("BRITISH-AIRWAYS.xlsx")) == "British Airways"
    assert derive_airline_name_from_filename(Path("Emirates.csv")) == "Emirates"


def test_discover_input_files_ignores_temp_and_bad_extensions(tmp_path):
    (tmp_path / "airline_a.csv").write_text("comment\nGreat flight\n")
    (tmp_path / "~$airline_b.xlsx").write_text("locked")
    (tmp_path / "notes.txt").write_text("not a data file")

    files = discover_input_files(tmp_path)
    names = {f.name for f in files}
    assert names == {"airline_a.csv"}


def test_load_all_airline_files_merges_and_tags_rows(tmp_path):
    df1 = pd.DataFrame({"comment": ["Good flight", "Bad flight"]})
    df2 = pd.DataFrame({"comment": ["Average flight"]})
    df1.to_csv(tmp_path / "air_arabia.csv", index=False)
    df2.to_csv(tmp_path / "emirates.csv", index=False)

    result = load_all_airline_files(tmp_path)
    assert len(result.data) == 3
    assert set(result.data["airline_name"]) == {"Air Arabia", "Emirates"}
    assert result.data["review_id"].is_unique
    assert not result.errors


def test_load_all_airline_files_skips_broken_file_without_raising(tmp_path):
    pd.DataFrame({"comment": ["Fine flight"]}).to_csv(tmp_path / "good.csv", index=False)
    (tmp_path / "broken.xlsx").write_text("not a real excel file")

    result = load_all_airline_files(tmp_path)
    assert len(result.data) == 1
    assert len(result.errors) == 1
    assert result.errors[0]["source_file"] == "broken.xlsx"
