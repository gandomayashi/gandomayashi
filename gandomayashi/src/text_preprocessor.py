"""Text cleaning and NLP preprocessing: sentence segmentation, tokenization,
lemmatization and n-gram extraction. Negation, intensifier and contrast words
are always preserved so downstream sentiment/aspect logic can use them.
"""

from __future__ import annotations

import re
import unicodedata

import nltk
import pandas as pd
from nltk.corpus import stopwords as nltk_stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import sent_tokenize, word_tokenize

from src.config import (
    CONTRAST_WORDS,
    INTENSIFIER_WORDS,
    NEGATION_WORDS,
    get_airline_name_stopwords,
    load_custom_stopwords,
)
from src.utils import get_logger

_ALWAYS_KEEP = NEGATION_WORDS | INTENSIFIER_WORDS | CONTRAST_WORDS
_NLTK_RESOURCES = [
    ("tokenizers/punkt", "punkt"),
    ("tokenizers/punkt_tab", "punkt_tab"),
    ("corpora/wordnet", "wordnet"),
    ("corpora/omw-1.4", "omw-1.4"),
    ("corpora/stopwords", "stopwords"),
    ("taggers/averaged_perceptron_tagger", "averaged_perceptron_tagger"),
    ("taggers/averaged_perceptron_tagger_eng", "averaged_perceptron_tagger_eng"),
]
_resources_ready = False


def ensure_nltk_resources() -> None:
    """Download required NLTK data quietly, once per process."""
    global _resources_ready
    if _resources_ready:
        return
    logger = get_logger()
    for path, package in _NLTK_RESOURCES:
        try:
            nltk.data.find(path)
        except LookupError:
            try:
                nltk.download(package, quiet=True)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Could not download NLTK resource '%s': %s", package, exc)
    _resources_ready = True


def normalize_unicode(text: str) -> str:
    return unicodedata.normalize("NFKC", text)


def clean_text_deep(text: str) -> str:
    """Full text-cleaning pass: HTML/URL/email removal, unicode
    normalization, lowercasing, whitespace normalization."""
    if not isinstance(text, str) or not text:
        return ""
    text = normalize_unicode(text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"\S+@\S+\.\S+", " ", text)
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s\.\!\?\,\;\:\'\-]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def segment_sentences(text: str) -> list[str]:
    """Split cleaned text into sentences. Falls back to a regex splitter if
    NLTK's punkt models are unavailable in this environment."""
    if not text:
        return []
    ensure_nltk_resources()
    try:
        return [s.strip() for s in sent_tokenize(text) if s.strip()]
    except Exception:  # noqa: BLE001
        return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]


def tokenize(text: str) -> list[str]:
    if not text:
        return []
    ensure_nltk_resources()
    try:
        return word_tokenize(text)
    except Exception:  # noqa: BLE001
        return re.findall(r"[a-z0-9']+", text)


_WORDNET_POS_MAP = {"J": "a", "N": "n", "V": "v", "R": "r"}


def _wordnet_pos(tag: str) -> str:
    return _WORDNET_POS_MAP.get(tag[0], "n")


_lemmatizer: WordNetLemmatizer | None = None


def _get_lemmatizer() -> WordNetLemmatizer:
    global _lemmatizer
    if _lemmatizer is None:
        _lemmatizer = WordNetLemmatizer()
    return _lemmatizer


def lemmatize_tokens(tokens: list[str]) -> list[str]:
    """Lemmatize tokens using POS-aware WordNet lemmatization (handles
    plurals and verb inflections)."""
    if not tokens:
        return []
    ensure_nltk_resources()
    lemmatizer = _get_lemmatizer()
    try:
        tagged = nltk.pos_tag(tokens)
    except Exception:  # noqa: BLE001
        tagged = [(t, "NN") for t in tokens]
    return [lemmatizer.lemmatize(tok, _wordnet_pos(tag)) for tok, tag in tagged]


_BASE_ENGLISH_STOPWORDS: set[str] | None = None


def _base_stopwords() -> set[str]:
    global _BASE_ENGLISH_STOPWORDS
    if _BASE_ENGLISH_STOPWORDS is None:
        ensure_nltk_resources()
        try:
            _BASE_ENGLISH_STOPWORDS = set(nltk_stopwords.words("english"))
        except Exception:  # noqa: BLE001
            _BASE_ENGLISH_STOPWORDS = set()
    return _BASE_ENGLISH_STOPWORDS


def build_stopword_set(airline_names: list[str]) -> set[str]:
    """Combine NLTK's base English stopwords with config/custom_stopwords.txt
    and airline-name tokens, while always keeping negation/intensifier/
    contrast words so sentiment logic can see them."""
    combined = _base_stopwords() | load_custom_stopwords() | get_airline_name_stopwords(airline_names)
    return combined - _ALWAYS_KEEP


def remove_stopwords(tokens: list[str], stopword_set: set[str]) -> list[str]:
    return [t for t in tokens if t.isalpha() and (t not in stopword_set)]


def build_ngrams(tokens: list[str], n: int) -> list[str]:
    if len(tokens) < n:
        return []
    return [" ".join(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]


def preprocess_comment(text: str, stopword_set: set[str]) -> dict:
    """Run the full preprocessing pipeline for one comment and return the
    intermediate artifacts needed by downstream modules."""
    cleaned = clean_text_deep(text)
    sentences = segment_sentences(cleaned)
    raw_tokens = tokenize(cleaned)
    lemmas = lemmatize_tokens(raw_tokens)
    filtered_lemmas = remove_stopwords(lemmas, stopword_set)
    return {
        "comment_clean_text": cleaned,
        "sentences": sentences,
        "tokens": raw_tokens,
        "lemmas": lemmas,
        "filtered_lemmas": filtered_lemmas,
    }


def add_preprocessing_columns(df: pd.DataFrame, comment_column: str = "comment_clean") -> pd.DataFrame:
    """Add tokenized/lemmatized/sentence columns to df in place-safe manner.
    Adds: comment_sentences, comment_tokens, comment_lemmas, comment_filtered_lemmas.
    """
    logger = get_logger()
    airline_names = df["airline_name"].dropna().unique().tolist() if "airline_name" in df.columns else []
    stopword_set = build_stopword_set(airline_names)

    sentences_col, tokens_col, lemmas_col, filtered_col = [], [], [], []
    for text in df[comment_column].fillna(""):
        result = preprocess_comment(text, stopword_set)
        sentences_col.append(result["sentences"])
        tokens_col.append(result["tokens"])
        lemmas_col.append(result["lemmas"])
        filtered_col.append(result["filtered_lemmas"])

    df = df.copy()
    df["comment_sentences"] = sentences_col
    df["comment_tokens"] = tokens_col
    df["comment_lemmas"] = lemmas_col
    df["comment_filtered_lemmas"] = filtered_col
    logger.info("Text preprocessing complete for %d comments", len(df))
    return df
