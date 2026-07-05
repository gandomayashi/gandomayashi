"""Aspect-based sentiment analysis pipeline over a reviews DataFrame."""

import pandas as pd

from config import LABEL_THRESHOLD, MIN_MENTIONS_FOR_LABEL
from feature_extraction import extract_features, detect_sentiment_for_feature, split_into_clauses
from text_utils import clean_text, normalize_persian_text


def analyze_reviews(df: pd.DataFrame, text_column: str, date_column: str | None = None) -> pd.DataFrame:
    """هر نظر را به بند تقسیم می‌کند، ویژگی‌های هر بند را پیدا و برای هر کدام
    احساس مستقل تشخیص می‌دهد. خروجی یک ردیف به ازای هر (نظر، ویژگی) است.

    اگر ``date_column`` داده شود (مثلاً ``date_gregorian``)، تاریخ همان نظر هم
    در ستون ``review_date`` تکرار می‌شود تا بعداً برای تحلیل روند زمانی
    (``trend_analysis.py``) استفاده شود.
    """
    rows = []
    has_date = date_column is not None and date_column in df.columns

    for _, row in df.iterrows():
        review_text = row[text_column]
        review_date = row[date_column] if has_date else None

        normalized = normalize_persian_text(review_text)
        clauses = split_into_clauses(normalized)

        for clause_raw in clauses:
            clause = clean_text(clause_raw)
            if not clause:
                continue

            for feature, matched_keyword in extract_features(clause):
                sentiment, positive_score, negative_score = detect_sentiment_for_feature(clause, feature)
                rows.append({
                    "review_text": review_text,
                    "review_date": review_date,
                    "feature": feature,
                    "matched_keyword": matched_keyword,
                    "clause": clause,
                    "sentiment": sentiment,
                    "positive_score": positive_score,
                    "negative_score": negative_score,
                })

    columns = [
        "review_text", "review_date", "feature", "matched_keyword", "clause",
        "sentiment", "positive_score", "negative_score",
    ]
    return pd.DataFrame(rows, columns=columns)


def build_summary_table(details_df: pd.DataFrame) -> pd.DataFrame:
    """جدول جزئیات را در سطح هر ویژگی جمع‌بندی و برچسب نهایی (قوت/ضعف) را تعیین می‌کند."""
    summary_columns = [
        "feature", "positive_count", "negative_count", "neutral_count",
        "total_mentions", "strength_score", "weakness_score", "final_label",
    ]

    if details_df.empty:
        return pd.DataFrame(columns=summary_columns)

    counts = details_df.groupby("feature")["sentiment"].value_counts().unstack(fill_value=0)
    for sentiment in ("positive", "negative", "neutral"):
        if sentiment not in counts.columns:
            counts[sentiment] = 0

    summary = pd.DataFrame({
        "feature": counts.index,
        "positive_count": counts["positive"].values,
        "negative_count": counts["negative"].values,
        "neutral_count": counts["neutral"].values,
    })

    summary["total_mentions"] = summary[["positive_count", "negative_count", "neutral_count"]].sum(axis=1)
    summary["strength_score"] = (summary["positive_count"] / summary["total_mentions"]).round(3)
    summary["weakness_score"] = (summary["negative_count"] / summary["total_mentions"]).round(3)

    def _final_label(row) -> str:
        if row["total_mentions"] < MIN_MENTIONS_FOR_LABEL:
            return "داده ناکافی"
        diff = row["strength_score"] - row["weakness_score"]
        if diff >= LABEL_THRESHOLD:
            return "نقطه قوت"
        if diff <= -LABEL_THRESHOLD:
            return "نقطه ضعف"
        return "خنثی/نامشخص"

    summary["final_label"] = summary.apply(_final_label, axis=1)
    summary = summary.sort_values("total_mentions", ascending=False).reset_index(drop=True)

    return summary[summary_columns]
