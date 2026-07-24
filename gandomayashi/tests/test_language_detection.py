"""Tests for src/language_detection.py"""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.language_detection import add_language_columns, detect_language


def test_detect_language_identifies_english():
    lang, confidence = detect_language("The flight was excellent and the crew was very friendly.")
    assert lang == "en"
    assert 0.0 <= confidence <= 1.0


def test_detect_language_handles_empty_text():
    lang, confidence = detect_language("")
    assert lang == "unknown"
    assert confidence == 0.0


def test_detect_language_handles_none():
    lang, confidence = detect_language(None)
    assert lang == "unknown"
    assert confidence == 0.0


def test_add_language_columns_never_drops_rows():
    df = pd.DataFrame({"comment_clean": ["good flight", "bon vol", None, ""]})
    result = add_language_columns(df)
    assert len(result) == len(df)
    assert "detected_language" in result.columns
    assert "language_confidence" in result.columns


def test_add_language_columns_missing_text_column():
    df = pd.DataFrame({"other": [1, 2]})
    result = add_language_columns(df, text_column="comment_clean")
    assert (result["detected_language"] == "unknown").all()
