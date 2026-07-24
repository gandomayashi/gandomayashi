"""Tests that negation/intensifier/contrast words survive stopword removal
in text_preprocessor.py (critical for correct sentiment/aspect analysis
in later stages)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import CONTRAST_WORDS, INTENSIFIER_WORDS, NEGATION_WORDS
from src.text_preprocessor import get_stopword_set, tokenize_for_keywords


def test_negation_words_are_not_in_stopword_set():
    stopword_set = get_stopword_set()
    for word in NEGATION_WORDS:
        assert word not in stopword_set, f"«{word}» نباید در stopwordها باشد"


def test_intensifier_words_are_not_in_stopword_set():
    stopword_set = get_stopword_set()
    for word in INTENSIFIER_WORDS:
        assert word not in stopword_set, f"«{word}» نباید در stopwordها باشد"


def test_contrast_words_are_not_in_stopword_set():
    stopword_set = get_stopword_set()
    for word in CONTRAST_WORDS:
        assert word not in stopword_set, f"«{word}» نباید در stopwordها باشد"


def test_tokenize_preserves_negation_in_context():
    tokens = tokenize_for_keywords("the seat was not comfortable at all")
    assert "not" in tokens


def test_tokenize_preserves_intensifier_in_context():
    tokens = tokenize_for_keywords("the crew was extremely rude")
    assert "extremely" in tokens


def test_tokenize_preserves_contrast_in_context():
    tokens = tokenize_for_keywords("the seat was comfortable but the food was bad")
    assert "but" in tokens


def test_tokenize_removes_common_stopwords_that_are_not_protected():
    tokens = tokenize_for_keywords("the flight was to the airport")
    assert "the" not in tokens
    assert "to" not in tokens
