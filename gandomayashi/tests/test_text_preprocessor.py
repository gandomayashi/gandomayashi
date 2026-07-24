"""Tests for src/text_preprocessor.py"""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.text_preprocessor import (
    clean_text_light,
    preprocess_reviews,
    protect_known_phrases,
    segment_sentences,
    tokenize_for_keywords,
)


def test_clean_text_light_strips_html_url_email():
    text = 'Check <b>this</b> out at http://example.com or email test@example.com'
    result = clean_text_light(text)
    assert "<b>" not in result
    assert "http" not in result
    assert "@" not in result


def test_clean_text_light_lowercases_and_keeps_sentence_punctuation():
    result = clean_text_light("The Flight Was GREAT! Wasn't it?")
    assert result == result.lower()
    assert "!" in result
    assert "?" in result


def test_clean_text_light_handles_missing_input():
    assert clean_text_light(None) == ""
    assert clean_text_light("") == ""


def test_segment_sentences_splits_on_sentence_boundaries():
    sentences = segment_sentences("The seat was comfortable. The food was bad!")
    assert len(sentences) == 2


def test_protect_known_phrases_joins_multiword_aspect_terms():
    result = protect_known_phrases("the cabin crew were on time")
    assert "cabin_crew" in result
    assert "on_time" in result


def test_tokenize_for_keywords_lemmatizes_content_words():
    tokens = tokenize_for_keywords("the seats were delayed by hours")
    assert "delay" in tokens
    assert "hour" in tokens


def test_tokenize_for_keywords_drops_pure_punctuation_and_numbers():
    tokens = tokenize_for_keywords("great !!! 3 4 5 flight")
    assert "!!!" not in tokens
    assert "3" not in tokens


def test_preprocess_reviews_adds_expected_columns():
    df = pd.DataFrame({"comment_clean": ["The flight was good, but the seat was bad."]})
    result = preprocess_reviews(df)
    assert "comment_processed" in result.columns
    assert "comment_sentences" in result.columns
    assert "comment_tokens" in result.columns
    assert isinstance(result["comment_tokens"].iloc[0], list)


def test_preprocess_reviews_handles_missing_text_column_gracefully():
    df = pd.DataFrame({"other_column": [1, 2]})
    result = preprocess_reviews(df, text_column="comment_clean")
    assert (result["comment_processed"] == "").all()
    assert all(tokens == [] for tokens in result["comment_tokens"])
