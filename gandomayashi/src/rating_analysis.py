"""Analysis of the seven service rating columns: descriptive statistics,
the overall service_average_score, airline ranking, and comparison between
numeric ratings and text-derived sentiment.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.aspect_matcher import get_aspect_rating_columns
from src.config import RATING_COLUMNS, Settings
from src.utils import get_logger


def add_service_average_score(df: pd.DataFrame, rating_columns: list[str] | None = None) -> pd.DataFrame:
    """Add service_average_score (mean of available ratings, NaN if none)
    and available_rating_count for every review."""
    cols = [c for c in (rating_columns or RATING_COLUMNS) if c in df.columns]
    df = df.copy()
    if not cols:
        df["service_average_score"] = np.nan
        df["available_rating_count"] = 0
        return df
    numeric = df[cols].apply(pd.to_numeric, errors="coerce")
    df["available_rating_count"] = numeric.notna().sum(axis=1)
    df["service_average_score"] = numeric.mean(axis=1)
    return df


def _rating_bucket_percentages(numeric: pd.Series, valid_min: float, valid_max: float) -> dict:
    valid = numeric.dropna()
    n = len(valid)
    result = {}
    for value in range(int(valid_min), int(valid_max) + 1):
        result[f"pct_rating_{value}"] = round(100 * (valid == value).sum() / n, 2) if n else 0.0
    result["pct_low_1_2"] = round(100 * valid.isin([1, 2]).sum() / n, 2) if n else 0.0
    result["pct_mid_3"] = round(100 * (valid == 3).sum() / n, 2) if n else 0.0
    result["pct_high_4_5"] = round(100 * valid.isin([4, 5]).sum() / n, 2) if n else 0.0
    return result


def rating_statistics(
    df: pd.DataFrame,
    settings: Settings,
    group_column: str | None = "airline_name",
) -> pd.DataFrame:
    """One row per (group, rating_column) with full descriptive statistics.
    Pass group_column=None for a single market-wide summary."""
    cols = [c for c in settings.rating_columns if c in df.columns]
    groups = df.groupby(group_column) if group_column else [("Market", df)]

    rows = []
    for group_name, group_df in groups:
        n_total = len(group_df)
        for col in cols:
            numeric = pd.to_numeric(group_df[col], errors="coerce")
            n_valid = int(numeric.notna().sum())
            row = {
                "group": group_name,
                "rating_column": col,
                "n_valid": n_valid,
                "n_missing": n_total - n_valid,
                "coverage_percent": round(100 * n_valid / n_total, 2) if n_total else 0.0,
                "mean": round(numeric.mean(), 3) if n_valid else np.nan,
                "median": numeric.median() if n_valid else np.nan,
                "std": round(numeric.std(), 3) if n_valid else np.nan,
                "min": numeric.min() if n_valid else np.nan,
                "max": numeric.max() if n_valid else np.nan,
                "q1": numeric.quantile(0.25) if n_valid else np.nan,
                "q3": numeric.quantile(0.75) if n_valid else np.nan,
            }
            row.update(_rating_bucket_percentages(numeric, settings.rating_valid_min, settings.rating_valid_max))
            rows.append(row)
    return pd.DataFrame(rows)


def rank_airlines_by_service(df: pd.DataFrame, settings: Settings) -> pd.DataFrame:
    """Rank airlines by mean service_average_score, excluding airlines with
    fewer valid-rating reviews than settings.min_reviews_per_airline."""
    if "service_average_score" not in df.columns:
        df = add_service_average_score(df, settings.rating_columns)

    grouped = df.groupby("airline_name").agg(
        n_reviews=("review_id", "count"),
        n_rated_reviews=("available_rating_count", lambda s: int((s > 0).sum())),
        mean_service_average=("service_average_score", "mean"),
        median_service_average=("service_average_score", "median"),
    ).reset_index()

    grouped["eligible_for_ranking"] = grouped["n_rated_reviews"] >= settings.min_reviews_per_airline
    ranked = grouped.copy()
    ranked.loc[~ranked["eligible_for_ranking"], "mean_service_average"] = np.nan
    ranked["rank"] = ranked["mean_service_average"].rank(ascending=False, method="min")
    return ranked.sort_values("mean_service_average", ascending=False, na_position="last").reset_index(drop=True)


def _numeric_rating_bucket(rating: float) -> str | None:
    if pd.isna(rating):
        return None
    if rating <= 2:
        return "negative"
    if rating == 3:
        return "neutral"
    return "positive"


def build_sentiment_rating_comparison(cleaned_df: pd.DataFrame, aspect_df: pd.DataFrame) -> pd.DataFrame:
    """For every review and every rated aspect, compare the numeric rating
    (bucketed 1-2=negative, 3=neutral, 4-5=positive) against the text-derived
    aspect sentiment, and classify as consistent / inconsistent /
    rating_missing / text_aspect_missing."""
    logger = get_logger()
    rating_to_aspect = {v: k for k, v in get_aspect_rating_columns().items() if v}

    if aspect_df.empty:
        text_agg = pd.DataFrame(columns=["review_id", "aspect", "sentiment_label", "sentiment_score"])
    else:
        text_agg = (
            aspect_df.groupby(["review_id", "aspect"])
            .agg(sentiment_label=("sentiment_label", lambda s: s.mode().iloc[0] if not s.mode().empty else "neutral"),
                 sentiment_score=("sentiment_score", "mean"))
            .reset_index()
        )

    rows = []
    for rating_col, aspect_id in rating_to_aspect.items():
        if rating_col not in cleaned_df.columns:
            continue
        subset = cleaned_df[["review_id", "airline_name", rating_col]].copy()
        subset = subset.merge(
            text_agg[text_agg["aspect"] == aspect_id][["review_id", "sentiment_label", "sentiment_score"]],
            on="review_id",
            how="left",
        )
        for _, r in subset.iterrows():
            numeric_rating = r[rating_col]
            text_label = r.get("sentiment_label")
            text_score = r.get("sentiment_score")
            numeric_bucket = _numeric_rating_bucket(numeric_rating)

            if numeric_bucket is None:
                status = "rating_missing"
            elif pd.isna(text_label):
                status = "text_aspect_missing"
            elif numeric_bucket == text_label:
                status = "consistent"
            else:
                status = "inconsistent"

            rows.append(
                {
                    "review_id": r["review_id"],
                    "airline_name": r["airline_name"],
                    "aspect": aspect_id,
                    "rating_column": rating_col,
                    "numeric_rating": numeric_rating,
                    "numeric_sentiment_bucket": numeric_bucket,
                    "text_sentiment_label": text_label,
                    "text_sentiment_score": text_score,
                    "comparison_status": status,
                }
            )

    result = pd.DataFrame(rows)
    logger.info("Sentiment/rating comparison built: %d rows", len(result))
    return result


def comparison_correlation_summary(comparison_df: pd.DataFrame, group_column: str = "airline_name") -> pd.DataFrame:
    """Pearson correlation between numeric_rating and text_sentiment_score,
    per aspect and group (e.g. airline)."""
    if comparison_df.empty:
        return pd.DataFrame()

    rows = []
    for (group_val, aspect), group in comparison_df.groupby([group_column, "aspect"]):
        valid = group.dropna(subset=["numeric_rating", "text_sentiment_score"])
        n = len(valid)
        corr = valid["numeric_rating"].corr(valid["text_sentiment_score"]) if n >= 3 else np.nan
        status_counts = group["comparison_status"].value_counts().to_dict()
        rows.append(
            {
                group_column: group_val,
                "aspect": aspect,
                "n_paired_observations": n,
                "correlation": round(corr, 3) if pd.notna(corr) else np.nan,
                "n_consistent": status_counts.get("consistent", 0),
                "n_inconsistent": status_counts.get("inconsistent", 0),
                "n_rating_missing": status_counts.get("rating_missing", 0),
                "n_text_aspect_missing": status_counts.get("text_aspect_missing", 0),
            }
        )
    return pd.DataFrame(rows).sort_values(["aspect", group_column]).reset_index(drop=True)


def extract_inconsistent_examples(comparison_df: pd.DataFrame, cleaned_df: pd.DataFrame, top_n: int = 5) -> pd.DataFrame:
    """Pull illustrative inconsistent cases: positive text with a low rating,
    negative text with a high rating, and neutral text with an extreme rating."""
    if comparison_df.empty:
        return pd.DataFrame()

    inconsistent = comparison_df[comparison_df["comparison_status"] == "inconsistent"].copy()
    if inconsistent.empty:
        return pd.DataFrame()

    text_lookup = cleaned_df.set_index("review_id")["comment_original"] if "comment_original" in cleaned_df.columns else None

    cases = []
    positive_low = inconsistent[(inconsistent["text_sentiment_label"] == "positive") & (inconsistent["numeric_rating"] <= 2)]
    negative_high = inconsistent[(inconsistent["text_sentiment_label"] == "negative") & (inconsistent["numeric_rating"] >= 4)]
    neutral_extreme = inconsistent[
        (inconsistent["text_sentiment_label"] == "neutral") & (inconsistent["numeric_rating"].isin([1, 5]))
    ]

    for label, subset in [
        ("positive_text_low_rating", positive_low),
        ("negative_text_high_rating", negative_high),
        ("neutral_text_extreme_rating", neutral_extreme),
    ]:
        sample = subset.head(top_n).copy()
        sample["example_type"] = label
        if text_lookup is not None:
            sample["review_text"] = sample["review_id"].map(text_lookup)
        cases.append(sample)

    return pd.concat(cases, ignore_index=True) if cases else pd.DataFrame()
