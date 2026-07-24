"""Tests for src/rating_analysis.py"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.rating_analysis import add_composite_scores, bayesian_weighted_rating, build_airline_ranking, build_per_metric_rankings


def test_add_composite_scores_computes_simple_and_weighted_means():
    df = pd.DataFrame({
        "seat_comfort": [4, 5],
        "cabin_staff_service": [4, 5],
        "food_and_beverages": [2, 5],
    })
    result = add_composite_scores(df)
    assert "composite_score_simple" in result.columns
    assert "composite_score_weighted" in result.columns
    assert result.loc[0, "ratings_available_count"] == 3


def test_add_composite_scores_skips_rows_below_minimum_available():
    df = pd.DataFrame({
        "seat_comfort": [4, None],
        "cabin_staff_service": [None, None],
    })
    result = add_composite_scores(df)
    # ردیف دوم فقط ۰ امتیاز موجود دارد -> کمتر از MINIMUM_AVAILABLE_RATINGS (۲) -> NaN
    assert pd.isna(result.loc[1, "composite_score_simple"])


def test_add_composite_scores_uses_only_available_ratings_for_a_record():
    df = pd.DataFrame({
        "seat_comfort": [5, 1],
        "cabin_staff_service": [5, None],
        "food_and_beverages": [5, 1],
    })
    result = add_composite_scores(df)
    # ردیف اول: هر سه امتیاز ۵ -> میانگین ساده باید ۵ باشد
    assert result.loc[0, "composite_score_simple"] == 5.0


def test_bayesian_weighted_rating_pulls_low_volume_toward_market_mean():
    # ایرلاین با فقط ۲ نظر و میانگین ۵ نباید امتیاز خام ۵ بگیرد؛ باید به سمت میانگین بازار (۳) کشیده شود
    score = bayesian_weighted_rating(mean_rating=5.0, review_count=2, minimum_votes=20, market_mean=3.0)
    assert score < 5.0
    assert score > 3.0


def test_build_airline_ranking_favors_high_volume_over_small_sample_perfect_score():
    # چند ایرلاین دیگر با امتیاز متوسط (~۳) تا میانگین بازار واقع‌بینانه پایین‌تر باشد،
    # وگرنه اگر بازار فقط از همین دو ایرلاین تشکیل شود، میانگین بازار خودش بالا
    # می‌شود و اثر «کشیده‌شدن به سمت میانگین» برای هر دو یکسان به نظر می‌رسد.
    baseline_airlines = ["Baseline"] * 100
    baseline_scores = [3.0] * 100

    df = pd.DataFrame({
        "airline_name": ["SmallButPerfect"] * 2 + ["LargeAndGood"] * 50 + baseline_airlines,
        "composite_score_weighted": [5.0] * 2 + [4.5] * 50 + baseline_scores,
    })
    ranking = build_airline_ranking(df, minimum_votes=20)
    top_airline = ranking.iloc[0]["airline_name"]
    assert top_airline == "LargeAndGood"


def test_build_airline_ranking_empty_when_column_missing():
    df = pd.DataFrame({"airline_name": ["A"]})
    ranking = build_airline_ranking(df, score_column="composite_score_weighted")
    assert ranking.empty


def test_build_per_metric_rankings_covers_each_rating_column():
    df = pd.DataFrame({
        "airline_name": ["A", "B"],
        "seat_comfort": [4, 2],
        "cabin_staff_service": [5, 3],
    })
    result = build_per_metric_rankings(df, minimum_votes=1)
    assert set(result["metric"]) == {"seat_comfort", "cabin_staff_service"}
