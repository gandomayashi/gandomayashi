"""Tests for src/keyword_analysis.py"""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.keyword_analysis import (
    build_aspect_keyword_report,
    build_keyword_report,
    log_odds_ratio,
    top_ngrams_by_count,
    top_ngrams_by_tfidf,
)


def test_top_ngrams_by_count_unigrams():
    tokens = pd.Series([
        ["delay", "delay", "rude"],
        ["delay", "crew"],
    ])
    result = top_ngrams_by_count(tokens, (1, 1))
    assert result.iloc[0]["ngram"] == "delay"
    assert result.iloc[0]["count"] == 3


def test_top_ngrams_by_count_bigrams():
    tokens = pd.Series([["on_time", "departure"], ["on_time", "departure"]])
    result = top_ngrams_by_count(tokens, (2, 2))
    assert "on_time departure" in result["ngram"].values


def test_top_ngrams_by_count_empty_input():
    result = top_ngrams_by_count(pd.Series([[], []]))
    assert result.empty


def test_top_ngrams_by_tfidf_returns_scores():
    tokens = pd.Series([["delay", "rude"], ["delay", "crew"], ["delay", "food"]])
    result = top_ngrams_by_tfidf(tokens, (1, 1))
    assert not result.empty
    assert "avg_tfidf" in result.columns


def test_log_odds_ratio_identifies_distinctive_word():
    # کلمه‌ی «delay» فقط در گروه ظاهر می‌شود، «crew» فقط در بقیه؛ delay باید
    # بالاترین z-score مثبت را در گروه بگیرد.
    group = pd.Series([["delay", "delay", "delay"]] * 10)
    rest = pd.Series([["crew", "crew", "crew"]] * 10)

    result = log_odds_ratio(group, rest, ngram_range=(1, 1))
    top_word = result.iloc[0]["ngram"]
    assert top_word == "delay"
    assert result.iloc[0]["log_odds_zscore"] > 0


def test_log_odds_ratio_empty_input_returns_empty_frame():
    result = log_odds_ratio(pd.Series([[]]), pd.Series([[]]))
    assert result.empty


def test_build_keyword_report_includes_expected_levels():
    df = pd.DataFrame({
        "airline_name": ["A", "A", "B", "B"],
        "sentiment_label": ["positive", "negative", "positive", "negative"],
        "comment_tokens": [
            ["friendly", "crew"],
            ["rude", "staff"],
            ["comfortable", "seat"],
            ["dirty", "cabin"],
        ],
    })
    report = build_keyword_report(df)
    assert "market_unigrams" in report
    assert "keywords_positive" in report
    assert "keywords_negative" in report
    assert "distinctive_by_airline" in report
    assert set(report["distinctive_by_airline"]["airline_name"]) == {"A", "B"}


def test_build_keyword_report_missing_token_column_returns_empty_dict():
    df = pd.DataFrame({"other": [1, 2]})
    report = build_keyword_report(df, token_column="comment_tokens")
    assert report == {}


def test_build_aspect_keyword_report_groups_by_aspect_and_label():
    df = pd.DataFrame({
        "aspect": ["seat_comfort", "seat_comfort", "punctuality"],
        "aspect_sentiment_label": ["positive", "negative", "negative"],
        "matched_clause": ["the seat was very comfortable", "the seat was cramped", "flight was delayed"],
    })
    result = build_aspect_keyword_report(df)
    assert not result.empty
    assert set(result["aspect"]) == {"seat_comfort", "punctuality"}


def test_build_aspect_keyword_report_empty_input():
    result = build_aspect_keyword_report(pd.DataFrame())
    assert result.empty
