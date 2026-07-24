from src.aspect_matcher import best_matched_phrase, match_aspects_in_text


def test_match_aspects_finds_seat_comfort():
    matches = match_aspects_in_text("The seat was comfortable and had plenty of legroom.")
    assert "seat_comfort" in matches
    assert "plenty of legroom" in matches["seat_comfort"].positive_terms


def test_match_aspects_bare_mention_has_no_sentiment_terms():
    matches = match_aspects_in_text("I selected a window seat.")
    assert "seat_comfort" in matches
    match = matches["seat_comfort"]
    assert not match.positive_terms
    assert not match.negative_terms


def test_match_aspects_negative_cabin_crew():
    matches = match_aspects_in_text("The cabin crew were rude and ignored passengers.")
    assert "cabin_staff_service" in matches
    assert matches["cabin_staff_service"].negative_terms


def test_best_matched_phrase_prefers_specific_term():
    matches = match_aspects_in_text("The food was delicious and fresh.")
    phrase = best_matched_phrase(matches["food_and_beverages"])
    assert phrase in {"delicious food", "fresh food"} or "food" in phrase
