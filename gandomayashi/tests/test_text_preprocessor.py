from src.text_preprocessor import (
    build_ngrams,
    build_stopword_set,
    clean_text_deep,
    lemmatize_tokens,
    segment_sentences,
    tokenize,
)


def test_clean_text_deep_strips_html_url_email():
    text = "Great flight! <br> See https://example.com or email me@example.com"
    cleaned = clean_text_deep(text)
    assert "http" not in cleaned
    assert "@" not in cleaned
    assert "<br>" not in cleaned
    assert "great flight" in cleaned


def test_segment_sentences_splits_on_punctuation():
    text = "The seat was comfortable. The food was cold! Was it late?"
    sentences = segment_sentences(text)
    assert len(sentences) == 3


def test_tokenize_and_lemmatize_handles_plurals():
    tokens = tokenize("the seats were comfortable")
    lemmas = lemmatize_tokens(tokens)
    assert "seat" in lemmas


def test_build_stopword_set_keeps_negation_and_removes_airline_name():
    stopwords = build_stopword_set(["Emirates"])
    assert "not" not in stopwords
    assert "never" not in stopwords
    assert "but" not in stopwords
    assert "emirates" in stopwords


def test_build_ngrams():
    tokens = ["cabin", "crew", "were", "friendly"]
    assert build_ngrams(tokens, 2) == ["cabin crew", "crew were", "were friendly"]
    assert build_ngrams(tokens, 5) == []
