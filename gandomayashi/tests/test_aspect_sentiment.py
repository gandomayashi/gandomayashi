"""Tests for src/aspect_sentiment.py -- including the worked examples from
the project specification itself, to confirm the pipeline reproduces them."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.aspect_matcher import AspectMatcher
from src.aspect_sentiment import analyze_aspects, compute_lexicon_score, score_aspect_clause
from src.text_preprocessor import preprocess_reviews

_matcher = AspectMatcher()
_weights = {"model_weight": 0.60, "lexicon_weight": 0.30, "rating_weight": 0.10}


def _analyze(comments: list[str], **extra_columns) -> pd.DataFrame:
    df = pd.DataFrame({"review_id": [f"r{i}" for i in range(len(comments))], "comment_clean": comments, **extra_columns})
    processed = preprocess_reviews(df)
    return analyze_aspects(processed, matcher=_matcher)


def test_spec_example_mixed_review_splits_into_two_independent_aspects():
    """«The cabin crew were friendly, but the food was terrible.» ->
    cabin_staff_service: positive, food_and_beverages: negative."""
    result = _analyze(["The cabin crew were friendly, but the food was terrible."])
    by_aspect = result.set_index("aspect")["aspect_sentiment_label"]

    assert by_aspect["cabin_staff_service"] == "positive"
    assert by_aspect["food_and_beverages"] == "negative"


def test_spec_example_bare_mention_is_neutral_not_positive():
    """«I selected a window seat.» -> seat_comfort: neutral (mere mention
    must not be auto-positive)."""
    result = _analyze(["I selected a window seat."])
    seat_rows = result[result["aspect"] == "seat_comfort"]
    assert len(seat_rows) == 1
    assert seat_rows.iloc[0]["aspect_sentiment_label"] == "neutral"


def test_spec_example_contrast_splits_seat_and_cleanliness_oppositely():
    """«The seat was comfortable but the cabin was dirty.» -> seat_comfort:
    positive, aircraft_and_cleanliness: negative."""
    result = _analyze(["The seat was comfortable but the cabin was dirty."])
    by_aspect = result.set_index("aspect")["aspect_sentiment_label"]

    assert by_aspect["seat_comfort"] == "positive"
    assert by_aspect["aircraft_and_cleanliness"] == "negative"


def test_compute_lexicon_score_positive_phrase():
    result = compute_lexicon_score("very comfortable seat", _matcher, "seat_comfort", negation_window=4)
    assert result["positive_count"] > 0
    assert result["lexicon_score"] > 0


def test_compute_lexicon_score_negated_positive_becomes_negative():
    """«not very comfortable» باید به‌عنوان شواهد منفی شمرده شود، نه مثبت
    («very comfortable» عین عبارتی است که در airline_aspects.yaml آمده)."""
    result = compute_lexicon_score("the seat was not very comfortable", _matcher, "seat_comfort", negation_window=4)
    assert result["negative_count"] > 0
    assert result["lexicon_score"] <= 0


def test_compute_lexicon_score_negated_negative_becomes_mild_positive():
    """«not cramped» باید نسبت به «cramped» ساده، منفی‌تر نباشد."""
    negated = compute_lexicon_score("the seat was not cramped", _matcher, "seat_comfort", negation_window=4)
    plain_negative = compute_lexicon_score("the seat was cramped", _matcher, "seat_comfort", negation_window=4)
    assert negated["lexicon_score"] > plain_negative["lexicon_score"]


def test_score_aspect_clause_uses_related_numeric_rating_as_signal():
    row_with_high_rating = pd.Series({"seat_comfort": 5})
    row_with_low_rating = pd.Series({"seat_comfort": 1})

    positive_threshold, negative_threshold = 0.20, -0.20

    high = score_aspect_clause(
        "the seat was okay", _matcher, "seat_comfort", row_with_high_rating,
        _weights, negation_window=4, positive_threshold=positive_threshold, negative_threshold=negative_threshold,
    )
    low = score_aspect_clause(
        "the seat was okay", _matcher, "seat_comfort", row_with_low_rating,
        _weights, negation_window=4, positive_threshold=positive_threshold, negative_threshold=negative_threshold,
    )
    # با متن یکسان، رکورد با امتیاز عددی بالاتر باید final_score بالاتری بگیرد
    assert high["aspect_sentiment_score"] > low["aspect_sentiment_score"]


def test_analyze_aspects_produces_expected_long_format_columns():
    result = _analyze(["Great seat but rude staff."])
    expected_columns = {
        "review_id", "aspect", "aspect_display_name", "matched_keyword", "matched_sentence",
        "matched_clause", "lexicon_positive_matches", "lexicon_negative_matches",
        "model_sentiment_score", "lexicon_sentiment_score", "aspect_sentiment_score",
        "aspect_sentiment_label", "aspect_sentiment_confidence", "low_confidence_flag",
        "related_rating_column", "related_numeric_rating", "rating_sentiment_consistency",
    }
    assert expected_columns.issubset(set(result.columns))


def test_analyze_aspects_empty_dataframe_returns_empty_with_columns():
    df = pd.DataFrame({"comment_sentences": [[]]})
    result = analyze_aspects(df, matcher=_matcher)
    assert result.empty
    assert "aspect" in result.columns
