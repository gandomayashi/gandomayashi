"""Tests for src/aspect_matcher.py"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.aspect_matcher import AspectMatcher, split_into_clauses

_matcher = AspectMatcher()


def test_multiword_phrase_matched_as_whole_not_broken_into_words():
    aspects = dict(_matcher.find_aspects("the flight departed on time"))
    assert "punctuality" in aspects
    assert aspects["punctuality"] == "on time"


def test_word_boundary_prevents_partial_match_of_late():
    # «delegate» و «later» نباید به‌عنوان تطبیق «late» شمرده شوند
    aspects = dict(_matcher.find_aspects("the delegate arrived later than expected"))
    assert "punctuality" not in aspects


def test_morphological_variants_of_delay_all_map_to_punctuality():
    for word in ("delay", "delays", "delayed", "delaying"):
        aspects = dict(_matcher.find_aspects(f"the flight was {word}"))
        assert "punctuality" in aspects, f"«{word}» باید به punctuality نگاشت شود"


def test_morphological_variants_of_cancel_all_map_to_punctuality():
    for word in ("cancel", "cancelled", "canceled", "cancellation"):
        aspects = dict(_matcher.find_aspects(f"flight {word}"))
        assert "punctuality" in aspects, f"«{word}» باید به punctuality نگاشت شود"


def test_overlapping_keywords_across_aspects_resolved_to_longer_phrase():
    # «cabin crew» (cabin_staff_service) نباید هم‌زمان aircraft_and_cleanliness
    # را هم از طریق کلمه‌ی تنهای «cabin» فعال کند
    aspects = dict(_matcher.find_aspects("the cabin crew were friendly"))
    assert "cabin_staff_service" in aspects
    assert "aircraft_and_cleanliness" not in aspects


def test_standalone_cabin_still_matches_cleanliness_without_crew_context():
    aspects = dict(_matcher.find_aspects("the cabin was dirty"))
    assert "aircraft_and_cleanliness" in aspects


def test_split_into_clauses_on_contrast_word():
    clauses = split_into_clauses("The seat was comfortable but the cabin was dirty.")
    assert len(clauses) == 2
    assert "comfortable" in clauses[0]
    assert "dirty" in clauses[1]


def test_split_into_clauses_no_contrast_word_returns_single_clause():
    clauses = split_into_clauses("The flight was great and the crew was helpful.")
    assert len(clauses) == 1


def test_find_aspects_empty_text_returns_empty_list():
    assert _matcher.find_aspects("") == []
    assert _matcher.find_aspects(None) == []
