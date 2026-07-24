"""Tests for src/sentiment_analysis.py"""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.sentiment_analysis import (
    analyze_sentiment,
    detect_mixed_sentiment,
    extract_sentiment_mismatches,
    label_from_score,
    score_with_vader,
    validate_sentiment_against_rating,
)


def test_score_with_vader_positive_text():
    score = score_with_vader("The flight was excellent and the crew was amazing.")
    assert score > 0.2


def test_score_with_vader_negative_text():
    score = score_with_vader("The flight was terrible and the crew was rude.")
    assert score < -0.2


def test_score_with_vader_empty_text():
    assert score_with_vader("") == 0.0


def test_label_from_score_thresholds():
    assert label_from_score(0.5, 0.2, -0.2) == "positive"
    assert label_from_score(-0.5, 0.2, -0.2) == "negative"
    assert label_from_score(0.0, 0.2, -0.2) == "neutral"


def test_detect_mixed_sentiment_true_when_both_sides_have_clear_polarity():
    text = "the crew was excellent but the food was terrible"
    assert detect_mixed_sentiment(text, positive_threshold=0.2, negative_threshold=-0.2) is True


def test_detect_mixed_sentiment_false_without_contrast_word():
    text = "the crew was excellent and the food was terrible"
    assert detect_mixed_sentiment(text, positive_threshold=0.2, negative_threshold=-0.2) is False


def test_detect_mixed_sentiment_false_for_purely_positive_text():
    text = "the crew was excellent and the food was great"
    assert detect_mixed_sentiment(text, positive_threshold=0.2, negative_threshold=-0.2) is False


def test_analyze_sentiment_adds_expected_columns():
    df = pd.DataFrame({"comment_processed": ["great flight", "terrible service", ""]})
    result = analyze_sentiment(df)
    for column in ("sentiment_score", "sentiment_label", "sentiment_confidence", "sentiment_method"):
        assert column in result.columns
    assert result.loc[0, "sentiment_label"] == "positive"
    assert result.loc[1, "sentiment_label"] == "negative"


def test_analyze_sentiment_detects_mixed_label():
    df = pd.DataFrame({"comment_processed": ["the crew was excellent but the food was terrible"]})
    result = analyze_sentiment(df)
    assert result.loc[0, "sentiment_label"] == "mixed"


def test_analyze_sentiment_missing_text_column_defaults_to_neutral():
    df = pd.DataFrame({"other": [1, 2]})
    result = analyze_sentiment(df, text_column="comment_processed")
    assert (result["sentiment_label"] == "neutral").all()


def test_validate_sentiment_against_rating_flags_mismatch():
    df = pd.DataFrame({
        "sentiment_label": ["negative", "positive"],
        "composite_score_weighted": [5.0, 5.0],
    })
    result = validate_sentiment_against_rating(df)
    assert result.loc[0, "sentiment_rating_mismatch"] == True
    assert result.loc[1, "sentiment_rating_mismatch"] == False


def test_validate_sentiment_against_rating_mixed_never_flagged():
    df = pd.DataFrame({"sentiment_label": ["mixed"], "composite_score_weighted": [1.0]})
    result = validate_sentiment_against_rating(df)
    assert result.loc[0, "sentiment_rating_mismatch"] == False


def test_extract_sentiment_mismatches_returns_only_flagged_rows():
    df = pd.DataFrame({
        "review_id": ["r1", "r2"],
        "airline_name": ["A", "A"],
        "comment_clean": ["bad", "good"],
        "composite_score_weighted": [5.0, 5.0],
        "sentiment_label": ["negative", "positive"],
        "sentiment_score": [-0.5, 0.5],
    })
    validated = validate_sentiment_against_rating(df)
    mismatches = extract_sentiment_mismatches(validated)
    assert len(mismatches) == 1
    assert mismatches.iloc[0]["review_id"] == "r1"
