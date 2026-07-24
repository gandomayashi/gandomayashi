from src.config import load_settings
from src.sentiment_analysis import contrast_aware_vader_score, label_from_score, score_comments, split_clauses


def test_split_clauses_on_contrast_word():
    clauses = split_clauses("The seat was comfortable, but the cabin staff were rude.")
    assert len(clauses) == 2
    assert clauses[0][1] is False
    assert clauses[1][1] is True
    assert "rude" in clauses[1][0]


def test_split_clauses_no_contrast_returns_single_clause():
    clauses = split_clauses("The flight was fine.")
    assert len(clauses) == 1
    assert clauses[0][1] is False


def test_label_from_score_thresholds():
    assert label_from_score(0.5, 0.05, -0.05) == "positive"
    assert label_from_score(-0.5, 0.05, -0.05) == "negative"
    assert label_from_score(0.0, 0.05, -0.05) == "neutral"


def test_neutral_sentence_scores_near_zero():
    score = contrast_aware_vader_score("I selected a window seat.")
    assert abs(score) < 0.2


def test_score_comments_batch_matches_expected_labels():
    settings = load_settings()
    texts = ["This was an excellent and wonderful flight!", "This was a terrible and awful flight."]
    result = score_comments(texts, settings)
    assert result.loc[0, "sentiment_label"] == "positive"
    assert result.loc[1, "sentiment_label"] == "negative"
