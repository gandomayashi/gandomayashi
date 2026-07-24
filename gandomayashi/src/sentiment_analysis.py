"""Comment-level and sentence-level sentiment scoring.

Supports three interchangeable methods, selected via config/settings.yaml
(sentiment.method): "vader" (default, always available), "transformer"
(optional, requires the `transformers`/`torch` extras), and "hybrid" (blends
transformer + VADER + an aviation-specific lexicon booster built from
config/airline_aspects.yaml positive/negative terms).

Negation and intensifiers are handled by VADER's own lexicon/booster logic.
Contrast conjunctions ("but", "however", ...) are handled explicitly by
splitting text into clauses and weighting the clause that follows the
contrast word more heavily, matching the rule in the spec: "The seat was
comfortable, but the cabin staff were rude." should not average out to a
falsely neutral score.
"""

from __future__ import annotations

import re
from functools import lru_cache

import numpy as np
import pandas as pd
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

from src.config import CONTRAST_WORDS, Settings, load_aspects
from src.utils import get_logger

_CONTRAST_PATTERN = re.compile(
    r"\b(" + "|".join(re.escape(w) for w in sorted(CONTRAST_WORDS, key=len, reverse=True)) + r")\b",
    flags=re.IGNORECASE,
)

_vader_analyzer: SentimentIntensityAnalyzer | None = None


def get_vader_analyzer() -> SentimentIntensityAnalyzer:
    global _vader_analyzer
    if _vader_analyzer is None:
        _vader_analyzer = SentimentIntensityAnalyzer()
    return _vader_analyzer


def split_clauses(text: str) -> list[tuple[str, bool]]:
    """Split text on contrast conjunctions. Returns (clause, is_after_contrast)
    pairs; the clause following a contrast word is flagged so callers can
    weight it more heavily."""
    if not text:
        return []
    parts = _CONTRAST_PATTERN.split(text)
    if len(parts) == 1:
        return [(text.strip(), False)]

    clauses: list[tuple[str, bool]] = []
    first_chunk = parts[0].strip()
    if first_chunk:
        clauses.append((first_chunk, False))
    i = 1
    while i < len(parts) - 1:
        # parts[i] is the matched contrast word, parts[i + 1] is the clause after it.
        clause = parts[i + 1].strip(" ,.;:")
        if clause:
            clauses.append((clause, True))
        i += 2
    return clauses if clauses else [(text.strip(), False)]


def vader_score(text: str) -> float:
    if not text or not text.strip():
        return 0.0
    return get_vader_analyzer().polarity_scores(text)["compound"]


def contrast_aware_vader_score(text: str) -> float:
    """Score full text with VADER, giving clauses after a contrast
    conjunction (but/however/...) roughly twice the weight of clauses before
    it, since the post-contrast clause usually carries the writer's main
    point ("comfortable seat, BUT rude staff" reads as net negative)."""
    clauses = split_clauses(text)
    if not clauses:
        return 0.0
    weighted_sum = 0.0
    weight_total = 0.0
    for clause, is_after_contrast in clauses:
        score = vader_score(clause)
        weight = 2.0 if is_after_contrast else 1.0
        weighted_sum += score * weight
        weight_total += weight
    return weighted_sum / weight_total if weight_total else 0.0


def label_from_score(score: float, positive_threshold: float, negative_threshold: float) -> str:
    if score >= positive_threshold:
        return "positive"
    if score <= negative_threshold:
        return "negative"
    return "neutral"


@lru_cache(maxsize=1)
def _build_lexicon_booster() -> tuple[frozenset[str], frozenset[str]]:
    """Build a flat set of aviation-domain positive/negative phrases from
    config/airline_aspects.yaml, used only by the 'hybrid' sentiment method."""
    aspects = load_aspects()
    positive_terms: set[str] = set()
    negative_terms: set[str] = set()
    for aspect in aspects.values():
        positive_terms.update(t.lower() for t in aspect.get("positive_terms", []))
        negative_terms.update(t.lower() for t in aspect.get("negative_terms", []))
    return frozenset(positive_terms), frozenset(negative_terms)


def _lexicon_adjustment(text: str) -> float:
    """Small bounded nudge toward positive/negative based on how many
    aviation-specific positive/negative phrases appear in the text."""
    if not text:
        return 0.0
    positive_terms, negative_terms = _build_lexicon_booster()
    text_lower = text.lower()
    pos_hits = sum(1 for term in positive_terms if term in text_lower)
    neg_hits = sum(1 for term in negative_terms if term in text_lower)
    raw = (pos_hits - neg_hits) * 0.05
    return float(np.clip(raw, -0.3, 0.3))


class TransformerUnavailableError(RuntimeError):
    pass


class _TransformerBackend:
    """Lazy-loaded singleton wrapper around a HuggingFace sentiment pipeline.
    Loads once, runs on GPU automatically if available, otherwise CPU."""

    _pipeline = None

    @classmethod
    def get_pipeline(cls, model_name: str):
        if cls._pipeline is not None:
            return cls._pipeline
        try:
            import torch
            from transformers import pipeline
        except ImportError as exc:
            raise TransformerUnavailableError(
                "transformers/torch are not installed; install the optional "
                "extras or set sentiment.method to 'vader' in settings.yaml"
            ) from exc

        device = 0 if torch.cuda.is_available() else -1
        cls._pipeline = pipeline(
            "sentiment-analysis", model=model_name, device=device, truncation=True
        )
        return cls._pipeline

    @classmethod
    def score_batch(cls, texts: list[str], model_name: str, batch_size: int) -> list[float]:
        pipe = cls.get_pipeline(model_name)
        cleaned = [t if t and t.strip() else "." for t in texts]
        results = pipe(cleaned, batch_size=batch_size, truncation=True)
        scores = []
        for res in results:
            sign = 1.0 if res["label"].upper().startswith("POS") else -1.0
            scores.append(sign * float(res["score"]))
        return scores


def score_comments(texts: list[str], settings: Settings) -> pd.DataFrame:
    """Score a list of comments with the configured method. Returns a
    DataFrame with sentiment_score, sentiment_label, sentiment_confidence."""
    logger = get_logger()
    method = settings.sentiment_method.lower()
    pos_thr, neg_thr = settings.positive_threshold, settings.negative_threshold

    if method == "vader":
        scores = [contrast_aware_vader_score(t) for t in texts]
    elif method == "transformer":
        try:
            scores = _TransformerBackend.score_batch(
                texts, settings.transformer_model, settings.sentiment_batch_size
            )
        except TransformerUnavailableError as exc:
            logger.warning("%s -- falling back to VADER", exc)
            scores = [contrast_aware_vader_score(t) for t in texts]
    elif method == "hybrid":
        vader_scores = [contrast_aware_vader_score(t) for t in texts]
        try:
            transformer_scores = _TransformerBackend.score_batch(
                texts, settings.transformer_model, settings.sentiment_batch_size
            )
        except TransformerUnavailableError as exc:
            logger.warning("%s -- hybrid will use VADER + lexicon only", exc)
            transformer_scores = vader_scores
        scores = [
            float(np.clip(0.5 * v + 0.5 * t + _lexicon_adjustment(text), -1.0, 1.0))
            for v, t, text in zip(vader_scores, transformer_scores, texts)
        ]
    else:
        logger.warning("Unknown sentiment method '%s', defaulting to VADER", method)
        scores = [contrast_aware_vader_score(t) for t in texts]

    labels = [label_from_score(s, pos_thr, neg_thr) for s in scores]
    confidences = [round(min(abs(s), 1.0), 4) for s in scores]
    return pd.DataFrame(
        {
            "sentiment_score": np.round(scores, 4),
            "sentiment_label": labels,
            "sentiment_confidence": confidences,
        }
    )


def score_single_text(text: str, settings: Settings) -> tuple[float, str, float]:
    """Convenience single-text version used by aspect-level scoring."""
    result = score_comments([text], settings)
    row = result.iloc[0]
    return float(row["sentiment_score"]), str(row["sentiment_label"]), float(row["sentiment_confidence"])


def add_sentiment_columns(df: pd.DataFrame, settings: Settings, text_column: str = "comment_clean") -> pd.DataFrame:
    """Add sentiment_score / sentiment_label / sentiment_confidence columns
    for every row of df, using batch scoring."""
    logger = get_logger()
    df = df.copy()
    texts = df[text_column].fillna("").astype(str).tolist()
    result = score_comments(texts, settings)
    df["sentiment_score"] = result["sentiment_score"].values
    df["sentiment_label"] = result["sentiment_label"].values
    df["sentiment_confidence"] = result["sentiment_confidence"].values
    counts = df["sentiment_label"].value_counts().to_dict()
    logger.info("Sentiment scoring complete (%s): %s", settings.sentiment_method, counts)
    return df
