"""Aspect-level sentiment: for every (review, sentence, clause, aspect)
combination detected by aspect_matcher, blend a model score (VADER on the
clause), a domain-lexicon score (positive/negative term matches, negation-
aware), and a rating-consistency signal into one final_aspect_sentiment_score,
producing the long-format output described in the spec.

A rating or a keyword mention alone never decides polarity -- "I selected a
window seat" produces seat_comfort=neutral, not positive, because there is
no lexicon evidence and the model score is near zero.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

from src.aspect_matcher import AspectMatcher, split_into_clauses
from src.config import NEGATION_WORDS, get_settings, setup_logging
from src.sentiment_analysis import score_with_vader

logger = setup_logging()

_TOKEN_PATTERN = re.compile(r"[a-z']+")

_OUTPUT_COLUMNS = [
    "review_id", "airline_name", "source_file", "date_flown", "flight_year", "flight_year_month",
    "type_of_traveller", "seat_type", "aspect", "aspect_display_name", "matched_keyword",
    "matched_phrase", "matched_sentence", "matched_clause", "lexicon_positive_matches",
    "lexicon_negative_matches", "model_sentiment_score", "lexicon_sentiment_score",
    "aspect_sentiment_score", "aspect_sentiment_label", "aspect_sentiment_confidence",
    "low_confidence_flag", "related_rating_column", "related_numeric_rating", "rating_sentiment_consistency",
]

_PASSTHROUGH_CANDIDATES = [
    "review_id", "airline_name", "source_file", "date_flown", "flight_year",
    "flight_year_month", "type_of_traveller", "seat_type",
]


def _is_negated(text_lower: str, match_start: int, window: int) -> bool:
    """بررسی می‌کند آیا در window کلمه‌ی قبل از یک تطبیق، کلمه‌ی نفی وجود دارد."""
    preceding_tokens = _TOKEN_PATTERN.findall(text_lower[:match_start])[-window:]
    return any(token in NEGATION_WORDS for token in preceding_tokens)


def compute_lexicon_score(clause: str, matcher: AspectMatcher, aspect_name: str, negation_window: int) -> dict:
    """امتیاز lexicon یک بند را برای یک جنبه‌ی مشخص حساب می‌کند (با مدیریت نفی)."""
    text_lower = clause.lower()
    positive_matches, negative_matches = matcher.get_lexicon_matches(clause, aspect_name)

    positive_count = 0.0
    negative_count = 0.0
    matched_terms: list[str] = []

    for term, start in positive_matches:
        if _is_negated(text_lower, start, negation_window):
            negative_count += 1
            matched_terms.append(f"{term} (negated)")
        else:
            positive_count += 1
            matched_terms.append(term)

    for term, start in negative_matches:
        if _is_negated(text_lower, start, negation_window):
            # «not bad» یعنی نظر منفیِ خنثی‌شده، نه واقعاً منفی و نه کاملاً مثبت
            positive_count += 0.5
            matched_terms.append(f"{term} (negated)")
        else:
            negative_count += 1
            matched_terms.append(term)

    total = positive_count + negative_count
    lexicon_score = round((positive_count - negative_count) / total, 3) if total else 0.0

    return {
        "lexicon_score": lexicon_score,
        "positive_count": positive_count,
        "negative_count": negative_count,
        "matched_terms": matched_terms,
    }


def score_aspect_clause(
    clause: str,
    matcher: AspectMatcher,
    aspect_name: str,
    row: pd.Series,
    weights: dict[str, float],
    negation_window: int,
    positive_threshold: float,
    negative_threshold: float,
) -> dict:
    """یک (بند، جنبه) را می‌سنجد و همه‌ی سیگنال‌ها/برچسب نهایی را برمی‌گرداند."""
    model_score = round(score_with_vader(clause), 3)
    lexicon_result = compute_lexicon_score(clause, matcher, aspect_name, negation_window)
    lexicon_score = lexicon_result["lexicon_score"]

    rating_column = matcher.get_rating_column(aspect_name)
    related_rating = row.get(rating_column) if rating_column and rating_column in row.index else np.nan
    has_rating = rating_column is not None and pd.notna(related_rating)
    rating_consistency_score = float((related_rating - 3) / 2) if has_rating else 0.0

    final_score = round(
        weights["model_weight"] * model_score
        + weights["lexicon_weight"] * lexicon_score
        + weights["rating_weight"] * rating_consistency_score,
        3,
    )

    has_positive_evidence = lexicon_result["positive_count"] > 0 or model_score >= positive_threshold
    has_negative_evidence = lexicon_result["negative_count"] > 0 or model_score <= negative_threshold

    if has_positive_evidence and has_negative_evidence:
        label = "mixed"
    elif final_score >= positive_threshold:
        label = "positive"
    elif final_score <= negative_threshold:
        label = "negative"
    else:
        label = "neutral"

    signals_agree = (
        (model_score >= 0) == (lexicon_score >= 0)
        if (model_score != 0 or lexicon_score != 0)
        else True
    )
    confidence = min(1.0, round(abs(final_score) + 0.3, 3))
    if not signals_agree:
        confidence = round(confidence * 0.6, 3)

    rating_sentiment_consistency: bool | None = None
    if has_rating:
        expected_sign = 1 if related_rating >= 4 else (-1 if related_rating <= 2 else 0)
        actual_sign = 1 if final_score >= positive_threshold else (-1 if final_score <= negative_threshold else 0)
        rating_sentiment_consistency = expected_sign == actual_sign

    return {
        "matched_phrase": ", ".join(lexicon_result["matched_terms"]),
        "lexicon_positive_matches": lexicon_result["positive_count"],
        "lexicon_negative_matches": lexicon_result["negative_count"],
        "model_sentiment_score": model_score,
        "lexicon_sentiment_score": lexicon_score,
        "aspect_sentiment_score": final_score,
        "aspect_sentiment_label": label,
        "aspect_sentiment_confidence": confidence,
        "related_rating_column": rating_column or "",
        "related_numeric_rating": related_rating if has_rating else np.nan,
        "rating_sentiment_consistency": rating_sentiment_consistency,
    }


def analyze_aspects(df: pd.DataFrame, matcher: AspectMatcher | None = None,
                     sentence_column: str = "comment_sentences") -> pd.DataFrame:
    """کل پایپ‌لاین تحلیل جنبه‌ای را روی یک دیتافریم اجرا می‌کند.

    خروجی: یک ردیف به ازای هر (نظر، جنبه‌ی مطرح‌شده در یک بند)، مطابق فرمت long
    توضیح‌داده‌شده در مشخصات پروژه.
    """
    matcher = matcher if matcher is not None else AspectMatcher()

    settings = get_settings()
    aspect_settings = settings.get("aspect_sentiment", {})
    sentiment_settings = settings.get("sentiment", {})

    weights = {
        "model_weight": aspect_settings.get("model_weight", 0.60),
        "lexicon_weight": aspect_settings.get("lexicon_weight", 0.30),
        "rating_weight": aspect_settings.get("rating_weight", 0.10),
    }
    negation_window = aspect_settings.get("negation_window", 4)
    minimum_confidence = aspect_settings.get("minimum_confidence", 0.55)
    positive_threshold = sentiment_settings.get("positive_threshold", 0.20)
    negative_threshold = sentiment_settings.get("negative_threshold", -0.20)

    passthrough_columns = [c for c in _PASSTHROUGH_CANDIDATES if c in df.columns]

    rows: list[dict] = []
    for _, row in df.iterrows():
        sentences = row.get(sentence_column)
        # نکته: بعد از ذخیره/بازخوانی parquet، لیست‌های پایتون به numpy.ndarray
        # تبدیل می‌شوند؛ pd.api.types.is_list_like هر دو حالت را می‌پذیرد.
        if not pd.api.types.is_list_like(sentences):
            sentences = []

        for sentence in sentences:
            for clause in split_into_clauses(sentence):
                for aspect_name, matched_keyword in matcher.find_aspects(clause):
                    scored = score_aspect_clause(
                        clause, matcher, aspect_name, row, weights,
                        negation_window, positive_threshold, negative_threshold,
                    )
                    scored["aspect"] = aspect_name
                    scored["aspect_display_name"] = matcher.get_display_name(aspect_name)
                    scored["matched_keyword"] = matched_keyword
                    scored["matched_sentence"] = sentence
                    scored["matched_clause"] = clause
                    scored["low_confidence_flag"] = scored["aspect_sentiment_confidence"] < minimum_confidence
                    for column in passthrough_columns:
                        scored[column] = row[column]
                    rows.append(scored)

    if not rows:
        return pd.DataFrame(columns=_OUTPUT_COLUMNS)

    result_df = pd.DataFrame(rows)
    for column in _OUTPUT_COLUMNS:
        if column not in result_df.columns:
            result_df[column] = np.nan

    logger.info("تحلیل جنبه‌ای پایان یافت: %d ردیف (نظر × جنبه) تولید شد.", len(result_df))
    return result_df[_OUTPUT_COLUMNS]


if __name__ == "__main__":
    from src.text_preprocessor import preprocess_reviews

    samples = pd.DataFrame({
        "review_id": ["r1", "r2", "r3"],
        "airline_name": ["Test Air"] * 3,
        "comment_clean": [
            "The cabin crew were friendly, but the food was terrible.",
            "I selected a window seat.",
            "The seat was comfortable but the cabin was dirty.",
        ],
        "cabin_staff_service": [4, np.nan, np.nan],
        "food_and_beverages": [1, np.nan, np.nan],
    })
    processed = preprocess_reviews(samples)
    result = analyze_aspects(processed)
    print(result[[
        "review_id", "aspect", "matched_keyword", "aspect_sentiment_label",
        "aspect_sentiment_score", "model_sentiment_score", "lexicon_sentiment_score",
    ]].to_string(index=False))
