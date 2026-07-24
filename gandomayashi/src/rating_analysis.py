"""Composite satisfaction scores and airline ranking.

Ranking is deliberately NOT a naive mean-of-ratings sort: an airline with 3
reviews averaging 5.0 should not outrank one with 2,000 reviews averaging
4.6. build_airline_ranking() uses a Bayesian/weighted-rating formula that
pulls low-volume airlines toward the market mean.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import MINIMUM_AVAILABLE_RATINGS, RATING_COLUMNS, RATING_WEIGHTS, setup_logging

logger = setup_logging()


def add_composite_scores(df: pd.DataFrame) -> pd.DataFrame:
    """composite_score_simple و composite_score_weighted را فقط از امتیازات
    موجودِ همان رکورد محاسبه می‌کند (نه با صفر جایگزین کردن مقادیر گمشده).

    اگر تعداد امتیازات موجود کمتر از MINIMUM_AVAILABLE_RATINGS باشد، امتیاز
    ترکیبی محاسبه نمی‌شود (NaN می‌ماند) تا رکوردهای کم‌داده گمراه‌کننده نباشند.
    """
    df = df.copy()
    present_columns = [c for c in RATING_COLUMNS if c in df.columns]

    if not present_columns:
        df["ratings_available_count"] = 0
        df["composite_score_simple"] = np.nan
        df["composite_score_weighted"] = np.nan
        return df

    ratings_matrix = df[present_columns]
    available_count = ratings_matrix.notna().sum(axis=1)
    enough_data = available_count >= MINIMUM_AVAILABLE_RATINGS

    simple_mean = ratings_matrix.mean(axis=1, skipna=True)

    weights = pd.Series({c: RATING_WEIGHTS.get(c, 1.0) for c in present_columns})
    weighted_sum = (ratings_matrix.fillna(0) * weights).sum(axis=1)
    weight_total = ratings_matrix.notna().astype(int).mul(weights, axis=1).sum(axis=1)
    weighted_mean = weighted_sum / weight_total.replace(0, np.nan)

    df["ratings_available_count"] = available_count
    df["composite_score_simple"] = simple_mean.where(enough_data).round(3)
    df["composite_score_weighted"] = weighted_mean.where(enough_data).round(3)

    return df


def bayesian_weighted_rating(mean_rating: float, review_count: int, minimum_votes: int, market_mean: float) -> float:
    """میانگین وزنی بیزی: weighted = (v/(v+m))*R + (m/(v+m))*C

    v=تعداد نظرات ایرلاین، R=میانگین ایرلاین، m=حداقل نظر برای اعتبار رتبه، C=میانگین بازار.
    """
    if pd.isna(mean_rating) or (review_count + minimum_votes) == 0:
        return np.nan
    return (review_count / (review_count + minimum_votes)) * mean_rating + (minimum_votes / (review_count + minimum_votes)) * market_mean


def build_airline_ranking(df: pd.DataFrame, score_column: str = "composite_score_weighted", minimum_votes: int = 20) -> pd.DataFrame:
    """رتبه‌بندی ایرلاین‌ها را بر اساس Bayesian weighted rating می‌سازد (نه صرفاً میانگین ساده)."""
    if "airline_name" not in df.columns or score_column not in df.columns:
        return pd.DataFrame()

    valid_scores = df[score_column].dropna()
    if valid_scores.empty:
        return pd.DataFrame()
    market_mean = float(valid_scores.mean())

    grouped = df.groupby("airline_name")[score_column].agg(["mean", "count"]).reset_index()
    grouped = grouped.rename(columns={"mean": "raw_mean", "count": "n_reviews"})
    grouped["raw_mean"] = grouped["raw_mean"].round(3)

    grouped["bayesian_score"] = grouped.apply(
        lambda row: round(bayesian_weighted_rating(row["raw_mean"], row["n_reviews"], minimum_votes, market_mean), 3),
        axis=1,
    )

    grouped = grouped.sort_values("bayesian_score", ascending=False).reset_index(drop=True)
    grouped.insert(0, "rank", grouped.index + 1)
    grouped["market_mean"] = round(market_mean, 3)

    logger.info("رتبه‌بندی ایرلاین‌ها بر اساس «%s» ساخته شد (میانگین بازار=%.3f).", score_column, market_mean)
    return grouped


def build_per_metric_rankings(df: pd.DataFrame, minimum_votes: int = 20) -> pd.DataFrame:
    """برای هر شاخص امتیازی (به‌علاوه‌ی امتیاز ترکیبی)، رتبه‌ی هر ایرلاین را جداگانه می‌سازد."""
    if "airline_name" not in df.columns:
        return pd.DataFrame()

    metric_columns = [c for c in RATING_COLUMNS if c in df.columns]
    metric_columns += [c for c in ("composite_score_simple", "composite_score_weighted") if c in df.columns]

    rows: list[dict] = []
    for metric in metric_columns:
        ranking = build_airline_ranking(df, score_column=metric, minimum_votes=minimum_votes)
        if ranking.empty:
            continue
        for _, row in ranking.iterrows():
            rows.append({
                "metric": metric,
                "airline_name": row["airline_name"],
                "rank": row["rank"],
                "bayesian_score": row["bayesian_score"],
                "raw_mean": row["raw_mean"],
                "n_reviews": row["n_reviews"],
            })

    return pd.DataFrame(rows)


if __name__ == "__main__":
    from src.data_cleaner import clean_dataset
    from src.data_loader import load_all_reviews
    from src.data_validator import validate_ratings

    reviews_df, _ = load_all_reviews()
    if reviews_df.empty:
        print("داده‌ای پیدا نشد.")
    else:
        validated_df, _ = validate_ratings(reviews_df)
        cleaned_df, _ = clean_dataset(validated_df)
        scored_df = add_composite_scores(cleaned_df)

        ranking = build_airline_ranking(scored_df)
        print("=== رتبه‌بندی کلی (composite_score_weighted) ===")
        print(ranking.to_string(index=False))

        per_metric = build_per_metric_rankings(scored_df)
        print("\n=== رتبه هر شاخص ===")
        print(per_metric.to_string(index=False))
