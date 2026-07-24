"""Per-aspect sentiment extraction, producing the long-format table described
in the project spec (outputs/processed_data/aspect_level_reviews.parquet).

For every review: split into sentences, split each sentence into contrast-
aware clauses ("comfortable seat, BUT rude staff" -> two clauses), find which
aspects each clause mentions, and score that clause's sentiment in isolation.
This keeps aspects on opposite sides of a "but"/"however" from contaminating
each other's sentiment, and ensures a bare mention with no charged language
(e.g. "I selected a window seat.") comes out neutral rather than positive.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from tqdm import tqdm

from src.aspect_matcher import (
    AspectMatch,
    best_matched_phrase,
    get_aspect_display_names,
    get_aspect_rating_columns,
    match_aspects_in_text,
)
from src.config import Settings
from src.sentiment_analysis import label_from_score, split_clauses, vader_score
from src.utils import as_token_list, get_logger

AMBIGUITY_CONFIDENCE_CAP = 0.3


@dataclass
class _AspectHit:
    aspect: str
    match: AspectMatch
    clause: str


def _iter_clause_aspect_hits(sentences: list[str]) -> list[_AspectHit]:
    hits: list[_AspectHit] = []
    for sentence in sentences:
        for clause, _is_after_contrast in split_clauses(sentence):
            matches = match_aspects_in_text(clause)
            for aspect_id, match in matches.items():
                hits.append(_AspectHit(aspect=aspect_id, match=match, clause=clause))
    return hits


def _score_hit(hit: _AspectHit, settings: Settings) -> tuple[float, str, float]:
    score = vader_score(hit.clause)
    label = label_from_score(score, settings.positive_threshold, settings.negative_threshold)
    confidence = round(min(abs(score), 1.0), 4)

    n_pos, n_neg = len(hit.match.positive_terms), len(hit.match.negative_terms)
    if n_pos > 0 and n_neg > 0 and abs(n_pos - n_neg) <= 0:
        # Roughly equal positive and negative evidence for this aspect in the
        # same clause: treat as neutral / low-confidence rather than picking
        # a side arbitrarily (spec section 10, point 10).
        label = "neutral"
        confidence = min(confidence, AMBIGUITY_CONFIDENCE_CAP)
    return round(score, 4), label, confidence


def build_aspect_level_reviews(df: pd.DataFrame, settings: Settings) -> pd.DataFrame:
    """Build the long-format aspect-level table: one row per aspect mention
    found in one review's clauses."""
    logger = get_logger()
    display_names = get_aspect_display_names()
    rating_columns = get_aspect_rating_columns()

    date_col = settings.date_column if settings.date_column in df.columns else "date_flown"
    traveller_col = settings.traveller_column if settings.traveller_column in df.columns else "type_of_traveller"

    rows: list[dict] = []
    records = df.to_dict(orient="records")
    for row_dict in tqdm(records, total=len(records), desc="Aspect matching"):
        sentences = as_token_list(row_dict.get("comment_sentences"))
        if not sentences:
            continue

        for hit in _iter_clause_aspect_hits(sentences):
            score, label, confidence = _score_hit(hit, settings)
            rating_col = rating_columns.get(hit.aspect)
            related_rating = row_dict.get(rating_col) if rating_col else None
            rows.append(
                {
                    "review_id": row_dict.get("review_id"),
                    "airline_name": row_dict.get("airline_name"),
                    "date_flown": row_dict.get(date_col),
                    "type_of_traveller": row_dict.get(traveller_col),
                    "aspect": hit.aspect,
                    "aspect_display_name": display_names.get(hit.aspect, hit.aspect),
                    "matched_keyword": hit.match.matched_terms[0] if hit.match.matched_terms else "",
                    "matched_phrase": best_matched_phrase(hit.match),
                    "matched_sentence": hit.clause,
                    "sentiment_score": score,
                    "sentiment_label": label,
                    "sentiment_confidence": confidence,
                    "related_rating_column": rating_col,
                    "related_numeric_rating": related_rating,
                }
            )

    result = pd.DataFrame(
        rows,
        columns=[
            "review_id",
            "airline_name",
            "date_flown",
            "type_of_traveller",
            "aspect",
            "aspect_display_name",
            "matched_keyword",
            "matched_phrase",
            "matched_sentence",
            "sentiment_score",
            "sentiment_label",
            "sentiment_confidence",
            "related_rating_column",
            "related_numeric_rating",
        ],
    )
    logger.info("Aspect-level table built: %d aspect mentions across %d reviews", len(result), len(df))
    return result


def aspect_summary_by_group(aspect_df: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
    """Aggregate aspect_df (long-format) into per-aspect (and per-group)
    mention counts, sentiment split percentages and top phrases."""
    if aspect_df.empty:
        return pd.DataFrame()

    rows = []
    group_keys = group_cols + ["aspect"]
    for keys, group in aspect_df.groupby(group_keys, dropna=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        n = len(group)
        n_pos = int((group["sentiment_label"] == "positive").sum())
        n_neg = int((group["sentiment_label"] == "negative").sum())
        n_neu = int((group["sentiment_label"] == "neutral").sum())

        pos_phrases = group.loc[group["sentiment_label"] == "positive", "matched_phrase"]
        neg_phrases = group.loc[group["sentiment_label"] == "negative", "matched_phrase"]
        neu_phrases = group.loc[group["sentiment_label"] == "neutral", "matched_phrase"]

        row = dict(zip(group_keys, keys))
        row.update(
            {
                "aspect_display_name": group["aspect_display_name"].iloc[0],
                "n_mentions": n,
                "n_positive": n_pos,
                "n_negative": n_neg,
                "n_neutral": n_neu,
                "pct_positive": round(100 * n_pos / n, 2) if n else 0.0,
                "pct_negative": round(100 * n_neg / n, 2) if n else 0.0,
                "pct_neutral": round(100 * n_neu / n, 2) if n else 0.0,
                "avg_sentiment_score": round(group["sentiment_score"].mean(), 4),
                "top_positive_phrase": pos_phrases.value_counts().idxmax() if not pos_phrases.empty else "",
                "top_negative_phrase": neg_phrases.value_counts().idxmax() if not neg_phrases.empty else "",
                "top_neutral_phrase": neu_phrases.value_counts().idxmax() if not neu_phrases.empty else "",
            }
        )
        rows.append(row)

    return pd.DataFrame(rows).sort_values("n_mentions", ascending=False).reset_index(drop=True)
