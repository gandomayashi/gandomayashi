"""Tests for src/time_series_analysis.py"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.time_series_analysis import (
    analyze_event_periods,
    build_aspect_trend_table,
    build_rating_trend_table,
    build_sentiment_trend_table,
    build_trend_tests_by_group,
    compare_recent_vs_prior,
    detect_emerging_declining_aspects,
    run_trend_test,
)


def test_build_rating_trend_table_computes_monthly_averages():
    dates = pd.date_range("2024-01-01", periods=6, freq="MS")
    df = pd.DataFrame({"date_flown_parsed": dates, "seat_comfort": [3, 4, 3, 5, 4, 5]})
    result = build_rating_trend_table(df, "seat_comfort", min_reviews=1)
    assert len(result) == 6
    assert "rolling_avg_3" in result.columns


def test_build_rating_trend_table_filters_low_sample_periods():
    dates = pd.to_datetime(["2024-01-01"] * 15 + ["2024-02-01"] * 2)
    df = pd.DataFrame({"date_flown_parsed": dates, "seat_comfort": [4] * 17})
    result = build_rating_trend_table(df, "seat_comfort", min_reviews=10)
    assert len(result) == 1
    assert result.iloc[0]["period"] == "2024-01"


def test_run_trend_test_detects_clear_upward_trend():
    values = [2.0 + 0.1 * i for i in range(12)]
    result = run_trend_test([f"p{i}" for i in range(12)], values)
    assert result["trend_slope"] > 0
    assert result["trend_p_value"] < 0.05
    assert "Improvement" in result["trend_direction"]


def test_run_trend_test_detects_clear_downward_trend():
    values = [5.0 - 0.1 * i for i in range(12)]
    result = run_trend_test([f"p{i}" for i in range(12)], values)
    assert result["trend_slope"] < 0
    assert "Decline" in result["trend_direction"]


def test_run_trend_test_flat_series_is_stable():
    values = [3.0] * 12
    result = run_trend_test([f"p{i}" for i in range(12)], values)
    assert result["trend_direction"] == "Insufficient Data" or result["trend_direction"] == "Stable"


def test_run_trend_test_insufficient_data():
    result = run_trend_test(["p0", "p1"], [3.0, 4.0])
    assert result["trend_direction"] == "Insufficient Data"


def test_build_trend_tests_by_group_separates_airlines():
    df = pd.DataFrame({
        "airline_name": ["A"] * 12 + ["B"] * 12,
        "period": [f"p{i}" for i in range(12)] * 2,
        "avg_rating": [2.0 + 0.1 * i for i in range(12)] + [5.0 - 0.1 * i for i in range(12)],
    })
    result = build_trend_tests_by_group(df, "avg_rating", group_column="airline_name")
    a_direction = result[result["airline_name"] == "A"]["trend_direction"].iloc[0]
    b_direction = result[result["airline_name"] == "B"]["trend_direction"].iloc[0]
    assert "Improvement" in a_direction
    assert "Decline" in b_direction


def test_compare_recent_vs_prior_detects_improvement():
    dates = pd.date_range("2024-01-01", periods=12, freq="MS")
    values = [2.0] * 6 + [4.0] * 6  # ۶ ماه اول بد، ۶ ماه اخیر خوب
    df = pd.DataFrame({"date": dates, "rating": values})
    result = compare_recent_vs_prior(df, "date", "rating", recent_months=6)
    assert result["recent_avg"] > result["previous_avg"]
    assert result["change"] > 0


def test_build_sentiment_trend_table_computes_percentages():
    dates = pd.to_datetime(["2024-01-01"] * 20)
    labels = ["positive"] * 15 + ["negative"] * 5
    df = pd.DataFrame({"date_flown_parsed": dates, "sentiment_label": labels, "sentiment_score": [0.5] * 20})
    result = build_sentiment_trend_table(df, min_reviews=1)
    assert len(result) == 1
    assert result.iloc[0]["pct_positive"] == 75.0
    assert result.iloc[0]["pct_negative"] == 25.0


def test_build_aspect_trend_table_computes_shares():
    df = pd.DataFrame({
        "date_flown": pd.to_datetime(["2024-01-01"] * 10),
        "aspect": ["seat_comfort"] * 6 + ["punctuality"] * 4,
        "aspect_sentiment_label": ["positive"] * 5 + ["negative"] + ["negative"] * 4,
        "aspect_sentiment_score": [0.5] * 5 + [-0.5] * 5,
    })
    result = build_aspect_trend_table(df, min_mentions=1)
    seat_row = result[result["aspect"] == "seat_comfort"].iloc[0]
    assert seat_row["mention_count"] == 6
    assert abs(seat_row["mention_share"] - 0.6) < 0.01


def test_analyze_event_periods_uses_settings_event_periods():
    dates = pd.to_datetime(["2019-01-01", "2020-06-01", "2023-01-01"])
    df = pd.DataFrame({"date": dates, "value": [4.0, 2.0, 4.5]})
    result = analyze_event_periods(df, "date", "value")
    assert not result.empty
    assert set(result["event"]) == {"pre_covid", "covid", "post_covid"}


def test_detect_emerging_declining_aspects_flags_increase():
    periods = [f"2024-{i:02d}" for i in range(1, 7)]
    rows = []
    for i, period in enumerate(periods):
        # سهم «wifi» به‌وضوح در حال افزایش، سهم «seat» ثابت
        rows.append({"aspect": "wifi_and_connectivity", "period": period, "mention_share": 0.05 + 0.05 * i})
        rows.append({"aspect": "seat_comfort", "period": period, "mention_share": 0.30})
    trend_table = pd.DataFrame(rows)

    result = detect_emerging_declining_aspects(trend_table, recent_periods=3)
    wifi_status = result[result["aspect"] == "wifi_and_connectivity"]["status"].iloc[0]
    seat_status = result[result["aspect"] == "seat_comfort"]["status"].iloc[0]
    assert wifi_status == "Emerging"
    assert seat_status == "Stable"
