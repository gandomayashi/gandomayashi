"""Tests for src/competitor_analysis.py"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.competitor_analysis import (
    build_importance_performance_matrix,
    build_performance_trend_matrix,
    compute_competitive_gaps,
    compute_service_consistency_score,
)

_rng = np.random.default_rng(0)


def test_compute_service_consistency_score_ranks_stable_above_volatile():
    df = pd.DataFrame({
        "airline_name": ["Stable"] * 30 + ["Volatile"] * 30,
        "rating": np.concatenate([_rng.normal(4.0, 0.2, 30), _rng.normal(4.0, 1.5, 30)]),
    })
    result = compute_service_consistency_score(df, "rating")
    stable_score = result[result["airline_name"] == "Stable"]["service_consistency_score"].iloc[0]
    volatile_score = result[result["airline_name"] == "Volatile"]["service_consistency_score"].iloc[0]
    assert stable_score > volatile_score


def test_compute_competitive_gaps_labels_best_as_market_leader():
    summary = pd.DataFrame({"airline_name": ["A", "B", "C", "D"], "score": [4.5, 3.8, 3.0, 2.0]})
    result = compute_competitive_gaps(summary, "score")
    assert result.iloc[0]["airline_name"] == "A"
    assert result.iloc[0]["competitive_position"] == "Market Leader"
    assert result.iloc[0]["gap_from_best"] == 0.0


def test_compute_competitive_gaps_labels_worst_as_critical_weakness():
    summary = pd.DataFrame({"airline_name": ["A", "B", "C", "D"], "score": [4.5, 3.8, 3.0, 2.0]})
    result = compute_competitive_gaps(summary, "score")
    worst_row = result[result["airline_name"] == "D"].iloc[0]
    assert worst_row["competitive_position"] == "Critical Weakness"
    assert worst_row["gap_from_market"] < 0


def test_build_performance_trend_matrix_assigns_correct_quadrants():
    perf = pd.DataFrame({"airline_name": ["A", "B", "C", "D"], "bayesian_score": [4.5, 3.8, 3.0, 2.0]})
    trend = pd.DataFrame({"airline_name": ["A", "B", "C", "D"], "trend_slope": [0.05, -0.02, 0.03, -0.05]})
    result = build_performance_trend_matrix(perf, trend)

    quadrant_by_airline = result.set_index("airline_name")["quadrant"]
    assert quadrant_by_airline["A"] == "High Performance - Improving"
    assert quadrant_by_airline["B"] == "High Performance - Declining"
    assert quadrant_by_airline["C"] == "Low Performance - Improving"
    assert quadrant_by_airline["D"] == "Low Performance - Declining"


def test_build_importance_performance_matrix_assigns_correct_zones():
    aspects = pd.DataFrame({
        "aspect": ["seat", "food", "wifi", "crew"],
        "mention_share": [0.40, 0.35, 0.05, 0.20],
        "net_score": [0.5, -0.3, 0.1, 0.6],
    })
    result = build_importance_performance_matrix(aspects)
    zone_by_aspect = result.set_index("aspect")["zone"]

    assert zone_by_aspect["seat"] == "Maintain Strength"
    assert zone_by_aspect["food"] == "Urgent Improvement"
    assert zone_by_aspect["wifi"] == "Low Priority"
    assert zone_by_aspect["crew"] == "Competitive Advantage"


def test_compute_competitive_gaps_empty_input():
    result = compute_competitive_gaps(pd.DataFrame({"airline_name": [], "score": []}), "score")
    assert result.empty
