"""Smoke tests for src/chart_exporter.py: every category function must produce
the expected PNG files on realistic synthetic data, and must degrade to an
empty list (never crash) when given empty/missing input tables.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import chart_exporter as ce
from src.aspect_matcher import AspectMatcher
from src.aspect_sentiment import analyze_aspects
from src.competitor_analysis import (
    build_importance_performance_matrix,
    build_performance_trend_matrix,
    compute_competitive_gaps,
    compute_service_consistency_score,
)
from src.data_cleaner import clean_dataset
from src.data_validator import validate_ratings
from src.descriptive_analysis import build_descriptive_report
from src.rating_analysis import add_composite_scores, build_airline_ranking, build_per_metric_rankings
from src.sentiment_analysis import analyze_sentiment, validate_sentiment_against_rating
from src.statistical_analysis import correlation_matrix
from src.swot_analysis import build_airline_swot, build_iranian_airline_opportunities
from src.text_preprocessor import preprocess_reviews
from src.time_series_analysis import (
    build_aspect_trend_table,
    build_rating_trend_table,
    build_sentiment_trend_table,
    build_trend_tests_by_group,
)
from src.topic_modeling import build_topic_model


@pytest.fixture(scope="module")
def analysis_bundle():
    """یک بار کل تحلیل را روی داده‌ی مصنوعی واقع‌گرایانه اجرا می‌کند و همه‌ی
    دیتافریم‌های میانی لازم برای تست هر دسته از نمودارها را برمی‌گرداند."""
    rng = np.random.default_rng(3)
    templates = {
        "positive": [
            "The cabin crew were friendly and the seat was very comfortable.",
            "Great flight, on time departure and excellent food.",
            "Smooth landing and the staff were helpful with baggage.",
        ],
        "negative": [
            "The flight was delayed for hours and the staff was rude.",
            "Terrible food and the seat was cramped.",
            "Lost my baggage and the wifi did not work at all.",
        ],
    }

    def make_airline(name, n, base_rating):
        comments, ratings = [], []
        for i in range(n):
            is_positive = rng.random() < 0.6
            base_text = rng.choice(templates["positive" if is_positive else "negative"])
            comments.append(f"{base_text} (flight #{i})")
            ratings.append(np.clip(round(rng.normal(base_rating + (0.7 if is_positive else -0.7), 0.5)), 1, 5))
        return pd.DataFrame({
            "comment": comments,
            "seat_comfort": ratings, "cabin_staff_service": ratings, "food_and_beverages": ratings,
            "wifi_and_connectivity": ratings,
            "type_of_traveller": rng.choice(["Solo Leisure", "Business"], n),
            "seat_type": rng.choice(["Economy Class", "Business Class"], n),
            "date_flown": rng.choice(pd.date_range("2023-01-01", "2024-06-01", freq="MS"), n),
            "overall_rating": rng.integers(1, 11, n),
            "airline": name,
        })

    df = pd.concat([
        make_airline("Test Air A", 60, 3.8),
        make_airline("Test Air B", 45, 2.8),
    ], ignore_index=True)
    df["review_id"] = [f"r{i:04d}" for i in range(len(df))]
    df["airline_name"] = df["airline"]
    df["source_file"] = "synthetic.xlsx"

    validated_df, _ = validate_ratings(df)
    cleaned_df, _ = clean_dataset(validated_df)
    scored_df = add_composite_scores(cleaned_df)
    processed_df = preprocess_reviews(scored_df)
    sentiment_df = analyze_sentiment(processed_df)
    full_df = validate_sentiment_against_rating(sentiment_df)

    matcher = AspectMatcher()
    aspects_df = analyze_aspects(full_df, matcher=matcher)

    rating_trend_df = build_rating_trend_table(full_df, "composite_score_weighted", group_column="airline_name", min_reviews=1)
    sentiment_trend_df = build_sentiment_trend_table(full_df, group_column="airline_name", min_reviews=1)
    market_sentiment_trend_df = build_sentiment_trend_table(full_df, min_reviews=1)
    aspect_trend_df = build_aspect_trend_table(aspects_df, min_mentions=1) if not aspects_df.empty else pd.DataFrame()
    trend_tests_df = (
        build_trend_tests_by_group(rating_trend_df, "avg_rating", group_column="airline_name")
        if not rating_trend_df.empty else pd.DataFrame()
    )

    ranking_df = build_airline_ranking(full_df, minimum_votes=5)
    per_metric_df = build_per_metric_rankings(full_df, minimum_votes=5)
    consistency_df = compute_service_consistency_score(full_df, "composite_score_weighted")
    gaps_df = compute_competitive_gaps(ranking_df, "bayesian_score")
    performance_trend_matrix_df = (
        build_performance_trend_matrix(ranking_df, trend_tests_df) if not trend_tests_df.empty else pd.DataFrame()
    )

    aspect_summary_df = pd.DataFrame()
    importance_performance_df = pd.DataFrame()
    if not aspects_df.empty:
        aspect_summary_df = aspects_df.groupby(["airline_name", "aspect"]).agg(
            net_score=("aspect_sentiment_score", "mean"), mention_count=("aspect", "size")).reset_index()
        market_summary = aspects_df.groupby("aspect").agg(
            net_score=("aspect_sentiment_score", "mean"), mention_count=("aspect", "size")).reset_index()
        market_summary["mention_share"] = (market_summary["mention_count"] / market_summary["mention_count"].sum()).round(3)
        importance_performance_df = build_importance_performance_matrix(market_summary)

    swot_by_airline = {}
    if not aspect_summary_df.empty:
        for airline in full_df["airline_name"].unique():
            swot_by_airline[airline] = build_airline_swot(airline, aspect_summary_df, gaps_df, trend_tests_df, consistency_df)

    opportunities_df = (
        build_iranian_airline_opportunities("Test Air A", aspect_summary_df) if not aspect_summary_df.empty else pd.DataFrame()
    )

    descriptive_report = build_descriptive_report(full_df)
    correlation_df = correlation_matrix(
        full_df, ["seat_comfort", "cabin_staff_service", "food_and_beverages", "wifi_and_connectivity", "composite_score_weighted"]
    )
    topics_df, assignments_df = build_topic_model(full_df)

    driver_importance_df = pd.DataFrame({
        "feature": ["seat_comfort", "cabin_staff_service", "wifi_and_connectivity"],
        "permutation_importance": [0.12, 0.08, 0.03],
        "importance_std": [0.01, 0.01, 0.01],
    })
    statistical_tests_df = pd.DataFrame({"grouping": ["type_of_traveller", "seat_type"], "eta_squared": [0.02, 0.05]})

    return {
        "df": full_df,
        "aspects_df": aspects_df,
        "descriptive_report": descriptive_report,
        "ranking_df": ranking_df,
        "per_metric_df": per_metric_df,
        "consistency_df": consistency_df,
        "gaps_df": gaps_df,
        "performance_trend_matrix_df": performance_trend_matrix_df,
        "aspect_summary_df": aspect_summary_df,
        "importance_performance_df": importance_performance_df,
        "swot_by_airline": swot_by_airline,
        "opportunities_df": opportunities_df,
        "rating_trend_df": rating_trend_df,
        "sentiment_trend_df": sentiment_trend_df,
        "market_sentiment_trend_df": market_sentiment_trend_df,
        "aspect_trend_df": aspect_trend_df,
        "correlation_df": correlation_df,
        "topics_df": topics_df,
        "assignments_df": assignments_df,
        "driver_importance_df": driver_importance_df,
        "statistical_tests_df": statistical_tests_df,
    }


def test_data_quality_charts_created(analysis_bundle, tmp_path):
    created = ce.export_data_quality_charts(analysis_bundle["df"], tmp_path)
    assert len(created) >= 5
    assert all(p.exists() for p in created)
    assert (tmp_path / "data_quality" / "review_count_by_airline.png").exists()


def test_rating_charts_created(analysis_bundle, tmp_path):
    created = ce.export_rating_charts(analysis_bundle["df"], analysis_bundle["descriptive_report"], tmp_path)
    assert len(created) >= 5
    assert all(p.exists() for p in created)
    assert (tmp_path / "ratings" / "rating_heatmap_airlines.png").exists()


def test_ranking_charts_created(analysis_bundle, tmp_path):
    created = ce.export_ranking_charts(
        analysis_bundle["ranking_df"], analysis_bundle["per_metric_df"], analysis_bundle["consistency_df"], tmp_path,
    )
    assert created
    assert (tmp_path / "rankings" / "airline_overall_ranking.png").exists()


def test_sentiment_charts_created(analysis_bundle, tmp_path):
    created = ce.export_sentiment_charts(analysis_bundle["df"], tmp_path)
    assert created
    assert (tmp_path / "sentiment" / "sentiment_share_by_airline.png").exists()


def test_aspect_charts_created(analysis_bundle, tmp_path):
    created = ce.export_aspect_charts(analysis_bundle["aspects_df"], analysis_bundle["aspect_summary_df"], tmp_path)
    assert created
    assert (tmp_path / "aspects" / "aspect_sentiment_heatmap.png").exists()


def test_strengths_weaknesses_charts_created(analysis_bundle, tmp_path):
    created = ce.export_strengths_weaknesses_charts(analysis_bundle["aspect_summary_df"], tmp_path)
    assert created


def test_traveller_and_seat_type_charts_created(analysis_bundle, tmp_path):
    traveller_created = ce.export_traveller_type_charts(analysis_bundle["df"], analysis_bundle["aspects_df"], tmp_path)
    seat_created = ce.export_seat_type_charts(analysis_bundle["df"], analysis_bundle["aspects_df"], tmp_path)
    assert traveller_created
    assert seat_created


def test_time_trend_charts_created(analysis_bundle, tmp_path):
    created = ce.export_time_trend_charts(
        analysis_bundle["rating_trend_df"], analysis_bundle["sentiment_trend_df"], analysis_bundle["aspect_trend_df"], tmp_path,
    )
    assert created
    market_created = ce.export_market_sentiment_trend_chart(analysis_bundle["market_sentiment_trend_df"], tmp_path)
    assert market_created
    assert (tmp_path / "time_trends" / "market_negative_sentiment_trend.png").exists()


def test_topic_modeling_charts_created(analysis_bundle, tmp_path):
    created = ce.export_topic_modeling_charts(
        analysis_bundle["topics_df"], analysis_bundle["assignments_df"], analysis_bundle["df"]["sentiment_label"], tmp_path,
    )
    assert created


def test_statistical_charts_created(analysis_bundle, tmp_path):
    created = ce.export_statistical_charts(
        analysis_bundle["correlation_df"], analysis_bundle["driver_importance_df"], "overall_rating",
        analysis_bundle["statistical_tests_df"], tmp_path,
    )
    assert created
    assert (tmp_path / "statistical_analysis" / "overall_rating_feature_importance.png").exists()


def test_competitive_charts_created(analysis_bundle, tmp_path):
    created = ce.export_competitive_charts(
        analysis_bundle["gaps_df"], analysis_bundle["consistency_df"], analysis_bundle["performance_trend_matrix_df"],
        analysis_bundle["importance_performance_df"], analysis_bundle["per_metric_df"], analysis_bundle["opportunities_df"], tmp_path,
    )
    assert created


def test_swot_charts_created(analysis_bundle, tmp_path):
    created = ce.export_swot_charts(analysis_bundle["swot_by_airline"], tmp_path)
    assert created


def test_executive_summary_folder_curation(analysis_bundle, tmp_path):
    figures_dir = tmp_path / "figures"
    ce.export_ranking_charts(analysis_bundle["ranking_df"], analysis_bundle["per_metric_df"], analysis_bundle["consistency_df"], figures_dir)
    ce.export_rating_charts(analysis_bundle["df"], analysis_bundle["descriptive_report"], figures_dir)
    ce.export_sentiment_charts(analysis_bundle["df"], figures_dir)

    copied = ce.build_executive_summary_folder(figures_dir)
    assert copied
    for path in copied:
        assert path.exists()
        assert path.parent.name == "executive_summary"


def test_saved_png_respects_configured_dpi(analysis_bundle, tmp_path):
    created = ce.export_ranking_charts(analysis_bundle["ranking_df"], analysis_bundle["per_metric_df"], pd.DataFrame(), tmp_path)
    assert created
    with Image.open(created[0]) as img:
        dpi = img.info.get("dpi")
        assert dpi is not None
        assert round(dpi[0]) == 300


def test_all_category_functions_handle_empty_input_without_crashing(tmp_path):
    empty = pd.DataFrame()
    assert ce.export_data_quality_charts(empty, tmp_path) == []
    assert ce.export_rating_charts(empty, {}, tmp_path) == []
    assert ce.export_ranking_charts(empty, empty, empty, tmp_path) == []
    assert ce.export_sentiment_charts(empty, tmp_path) == []
    assert ce.export_aspect_charts(empty, empty, tmp_path) == []
    assert ce.export_strengths_weaknesses_charts(empty, tmp_path) == []
    assert ce.export_traveller_type_charts(empty, empty, tmp_path) == []
    assert ce.export_seat_type_charts(empty, empty, tmp_path) == []
    assert ce.export_time_trend_charts(empty, empty, empty, tmp_path) == []
    assert ce.export_market_sentiment_trend_chart(empty, tmp_path) == []
    assert ce.export_topic_modeling_charts(empty, empty, None, tmp_path) == []
    assert ce.export_statistical_charts(empty, empty, "", empty, tmp_path) == []
    assert ce.export_competitive_charts(empty, empty, empty, empty, empty, empty, tmp_path) == []
    assert ce.export_swot_charts({}, tmp_path) == []
    assert ce.build_executive_summary_folder(tmp_path / "figures") == []


def test_get_airline_color_map_is_stable_across_calls():
    first = ce.get_airline_color_map(["Alpha Air", "Beta Air"])
    second = ce.get_airline_color_map(["Alpha Air", "Beta Air", "Gamma Air"])
    assert first["Alpha Air"] == second["Alpha Air"]
    assert first["Beta Air"] == second["Beta Air"]


def test_slugify_produces_filesystem_safe_names():
    assert ce.slugify("Air Arabia") == "air_arabia"
    assert ce.slugify("Qatar Airways!!") == "qatar_airways"
    assert ce.slugify("") == "unknown"
