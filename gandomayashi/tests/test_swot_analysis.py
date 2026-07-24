"""Tests for src/swot_analysis.py"""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.swot_analysis import build_airline_swot, build_iranian_airline_opportunities


def _sample_aspect_summary() -> pd.DataFrame:
    return pd.DataFrame({
        "airline_name": ["Iran Air", "Iran Air", "Emirates", "Emirates", "Qatar Airways", "Qatar Airways"],
        "aspect": ["seat_comfort", "wifi_and_connectivity"] * 3,
        "net_score": [0.3, -0.4, 0.5, -0.3, 0.4, -0.35],
        "mention_count": [50, 20, 80, 30, 70, 25],
    })


def test_build_airline_swot_identifies_strength_from_aspect_summary():
    swot = build_airline_swot("Iran Air", _sample_aspect_summary(), pd.DataFrame(), pd.DataFrame(), pd.DataFrame())
    assert any("seat_comfort" in s for s in swot["strengths"])


def test_build_airline_swot_identifies_weakness_from_aspect_summary():
    swot = build_airline_swot("Iran Air", _sample_aspect_summary(), pd.DataFrame(), pd.DataFrame(), pd.DataFrame())
    assert any("wifi_and_connectivity" in w for w in swot["weaknesses"])


def test_build_airline_swot_uses_gap_for_strength_or_weakness():
    gaps = pd.DataFrame({"airline_name": ["Iran Air"], "gap_from_market": [0.5]})
    swot = build_airline_swot("Iran Air", _sample_aspect_summary(), gaps, pd.DataFrame(), pd.DataFrame())
    assert any("بالاتر از میانگین بازار" in s for s in swot["strengths"])


def test_build_airline_swot_uses_declining_trend_as_threat():
    trends = pd.DataFrame({"airline_name": ["Iran Air"], "trend_direction": ["Decline"], "trend_slope": [-0.03]})
    swot = build_airline_swot("Iran Air", _sample_aspect_summary(), pd.DataFrame(), trends, pd.DataFrame())
    assert any("کاهش" in t for t in swot["threats"])


def test_build_airline_swot_excludes_own_weakness_from_opportunities():
    # هر دو Iran Air و رقبا در wifi ضعیف‌اند؛ نباید به‌عنوان فرصت گزارش شود
    swot = build_airline_swot("Iran Air", _sample_aspect_summary(), pd.DataFrame(), pd.DataFrame(), pd.DataFrame())
    assert not any("wifi_and_connectivity" in o for o in swot["opportunities"])


def test_build_iranian_airline_opportunities_flags_shared_competitor_weakness():
    result = build_iranian_airline_opportunities("Iran Air", _sample_aspect_summary())
    assert "wifi_and_connectivity" in result["aspect"].values
    row = result[result["aspect"] == "wifi_and_connectivity"].iloc[0]
    assert row["n_weak_competitors"] == 2
    assert row["opportunity_type"] == "فرصت بهبود برای تمایز رقابتی"


def test_build_iranian_airline_opportunities_marks_immediate_differentiation():
    df = pd.DataFrame({
        "airline_name": ["Iran Air", "Emirates", "Qatar Airways"],
        "aspect": ["ground_service"] * 3,
        "net_score": [0.4, -0.3, -0.35],
        "mention_count": [40, 30, 25],
    })
    result = build_iranian_airline_opportunities("Iran Air", df)
    assert result.iloc[0]["opportunity_type"] == "تمایز فوری (ما همین حالا در این جنبه خوب عمل می‌کنیم)"


def test_build_iranian_airline_opportunities_empty_when_no_shared_weakness():
    df = pd.DataFrame({
        "airline_name": ["Iran Air", "Emirates"],
        "aspect": ["seat_comfort"] * 2,
        "net_score": [0.4, 0.5],
        "mention_count": [40, 50],
    })
    result = build_iranian_airline_opportunities("Iran Air", df)
    assert result.empty
