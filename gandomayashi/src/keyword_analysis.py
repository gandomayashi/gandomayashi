"""Word/phrase frequency and TF-IDF analysis: top words, bigrams, trigrams,
distinguishing terms per airline, and top terms broken down by sentiment.
Airline names and stopwords are always excluded so results reflect actual
service feedback rather than airline-name repetition.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

from src.config import SENTIMENT_LABELS, Settings
from src.text_preprocessor import build_stopword_set
from src.utils import get_logger

MARKET_LABEL = "Market (All Airlines)"
_TOKEN_PATTERN = r"(?u)\b[a-zA-Z][a-zA-Z\-]+\b"


def _ngram_frequencies(texts: list[str], stopwords: set[str], n: int, top_n: int) -> list[tuple[str, int]]:
    texts = [t for t in texts if isinstance(t, str) and t.strip()]
    if not texts:
        return []
    try:
        vectorizer = CountVectorizer(
            ngram_range=(n, n), stop_words=list(stopwords), token_pattern=_TOKEN_PATTERN, min_df=1
        )
        matrix = vectorizer.fit_transform(texts)
    except ValueError:
        return []
    sums = np.asarray(matrix.sum(axis=0)).ravel()
    terms = vectorizer.get_feature_names_out()
    order = np.argsort(-sums)[:top_n]
    return [(terms[i], int(sums[i])) for i in order if sums[i] > 0]


def top_ngrams_by_group(
    df: pd.DataFrame,
    settings: Settings,
    n: int,
    top_n: int,
    text_column: str = "comment_clean",
    group_column: str = "airline_name",
    include_market: bool = True,
) -> pd.DataFrame:
    """Long-format table: group, rank, term, count -- for one n-gram size."""
    all_airlines = df["airline_name"].dropna().unique().tolist() if "airline_name" in df.columns else []
    stopwords = build_stopword_set(all_airlines)

    rows = []
    for group_val, sub in df.groupby(group_column):
        for rank, (term, count) in enumerate(
            _ngram_frequencies(sub[text_column].dropna().tolist(), stopwords, n, top_n), start=1
        ):
            rows.append({group_column: group_val, "rank": rank, "term": term, "count": count})

    if include_market:
        for rank, (term, count) in enumerate(
            _ngram_frequencies(df[text_column].dropna().tolist(), stopwords, n, top_n), start=1
        ):
            rows.append({group_column: MARKET_LABEL, "rank": rank, "term": term, "count": count})

    return pd.DataFrame(rows)


def build_top_words_bigrams_trigrams(df: pd.DataFrame, settings: Settings) -> dict[str, pd.DataFrame]:
    """The three tables required by the spec: top_words, top_bigrams, top_trigrams,
    each covering every airline plus the market total."""
    return {
        "top_words": top_ngrams_by_group(df, settings, 1, settings.top_words_count),
        "top_bigrams": top_ngrams_by_group(df, settings, 2, settings.top_bigrams_count),
        "top_trigrams": top_ngrams_by_group(df, settings, 3, settings.top_trigrams_count),
    }


def tfidf_distinguishing_terms(
    df: pd.DataFrame, settings: Settings, text_column: str = "comment_clean", group_column: str = "airline_name"
) -> pd.DataFrame:
    """TF-IDF terms that most distinguish each airline from the rest of the
    market: one 'document' per airline (its concatenated review text)."""
    logger = get_logger()
    all_airlines = df["airline_name"].dropna().unique().tolist() if "airline_name" in df.columns else []
    stopwords = build_stopword_set(all_airlines)

    groups = df.groupby(group_column)[text_column].apply(lambda s: " ".join(s.dropna()))
    group_names = groups.index.tolist()
    corpus = groups.tolist()
    if len(corpus) < 2 or not any(corpus):
        logger.warning("Not enough data to compute TF-IDF distinguishing terms")
        return pd.DataFrame()

    try:
        vectorizer = TfidfVectorizer(
            ngram_range=(settings.ngram_min, min(settings.ngram_max, 2)),
            stop_words=list(stopwords),
            token_pattern=_TOKEN_PATTERN,
            min_df=1,
        )
        matrix = vectorizer.fit_transform(corpus)
    except ValueError:
        return pd.DataFrame()

    terms = vectorizer.get_feature_names_out()
    rows = []
    for i, name in enumerate(group_names):
        row = matrix[i].toarray().ravel()
        order = np.argsort(-row)[: settings.top_words_count]
        for rank, idx in enumerate(order, start=1):
            if row[idx] <= 0:
                continue
            rows.append(
                {group_column: name, "rank": rank, "term": terms[idx], "tfidf_score": round(float(row[idx]), 4)}
            )
    return pd.DataFrame(rows)


def sentiment_terms_table(
    df: pd.DataFrame,
    settings: Settings,
    sentiment_label: str,
    text_column: str = "comment_clean",
    group_column: str = "airline_name",
    sentiment_column: str = "sentiment_label",
    top_words: int = 30,
    top_bigrams: int = 20,
    top_trigrams: int = 20,
) -> pd.DataFrame:
    """Combined unigram/bigram/trigram frequency table for one sentiment
    class (positive/negative/neutral), per airline plus market total."""
    subset = df[df[sentiment_column] == sentiment_label]
    if subset.empty:
        return pd.DataFrame()

    frames = []
    for n, top_n in ((1, top_words), (2, top_bigrams), (3, top_trigrams)):
        table = top_ngrams_by_group(subset, settings, n, top_n, text_column, group_column)
        if not table.empty:
            table.insert(1, "ngram_size", n)
        frames.append(table)
    return pd.concat(frames, ignore_index=True) if any(not f.empty for f in frames) else pd.DataFrame()


def build_sentiment_term_tables(df: pd.DataFrame, settings: Settings) -> dict[str, pd.DataFrame]:
    """Positive_Terms / Negative_Terms / Neutral_Terms tables, one per
    sentiment label, covering every airline and the market."""
    if "sentiment_label" not in df.columns:
        return {label: pd.DataFrame() for label in SENTIMENT_LABELS}
    return {label: sentiment_terms_table(df, settings, label) for label in SENTIMENT_LABELS}
