"""Tests for src/statistical_analysis.py"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.statistical_analysis import (
    compare_groups,
    compute_vif,
    correlation_matrix,
    correlation_with_target,
    games_howell,
    run_dunn_test,
    run_tukey_hsd,
    welch_anova,
)

_rng = np.random.default_rng(0)


def test_compare_groups_detects_real_difference_unequal_variance():
    df = pd.DataFrame({
        "rating": np.concatenate([_rng.normal(4.2, 0.5, 40), _rng.normal(3.0, 1.5, 40)]),
        "group": ["A"] * 40 + ["B"] * 40,
    })
    result = compare_groups(df, "rating", "group")
    assert result["significant"] is True
    assert result["test"] == "Welch ANOVA"
    assert result["equal_variance"] is False
    assert "posthoc" in result
    assert result["posthoc_method"] == "Games-Howell"


def test_compare_groups_no_real_difference_is_not_significant():
    df = pd.DataFrame({
        "rating": np.concatenate([_rng.normal(3.5, 0.5, 50), _rng.normal(3.5, 0.5, 50)]),
        "group": ["A"] * 50 + ["B"] * 50,
    })
    result = compare_groups(df, "rating", "group")
    assert result["significant"] is False
    assert "posthoc" not in result


def test_compare_groups_equal_variance_uses_anova_and_tukey():
    df = pd.DataFrame({
        "rating": np.concatenate([_rng.normal(4.0, 0.5, 50), _rng.normal(2.5, 0.5, 50)]),
        "group": ["A"] * 50 + ["B"] * 50,
    })
    result = compare_groups(df, "rating", "group")
    assert result["test"] == "ANOVA"
    assert result["equal_variance"] is True
    assert result["posthoc_method"] == "Tukey HSD"


def test_compare_groups_insufficient_groups():
    df = pd.DataFrame({"rating": [4, 5], "group": ["A", "A"]})
    result = compare_groups(df, "rating", "group")
    assert result["test"] == "insufficient_groups"


def test_welch_anova_matches_scipy_f_oneway_direction_for_clear_difference():
    groups = [_rng.normal(5, 1, 30), _rng.normal(1, 1, 30)]
    f_stat, p_value = welch_anova(groups)
    assert p_value < 0.01
    assert f_stat > 0


def test_run_tukey_hsd_flags_significant_pair():
    df = pd.DataFrame({
        "value": np.concatenate([_rng.normal(5, 0.3, 30), _rng.normal(2, 0.3, 30)]),
        "group": ["A"] * 30 + ["B"] * 30,
    })
    result = run_tukey_hsd(df, "value", "group")
    assert bool(result.iloc[0]["reject"]) is True


def test_games_howell_flags_significant_pair():
    df = pd.DataFrame({
        "value": np.concatenate([_rng.normal(5, 0.3, 30), _rng.normal(2, 1.5, 30)]),
        "group": ["A"] * 30 + ["B"] * 30,
    })
    result = games_howell(df, "value", "group")
    assert result.iloc[0]["significant"] == True


def test_run_dunn_test_flags_significant_pair():
    df = pd.DataFrame({
        "value": np.concatenate([_rng.normal(5, 0.3, 30), _rng.normal(2, 0.3, 30)]),
        "group": ["A"] * 30 + ["B"] * 30,
    })
    result = run_dunn_test(df, "value", "group")
    assert result.iloc[0]["significant"] == True


def test_correlation_matrix_returns_symmetric_matrix():
    df = pd.DataFrame({"a": [1, 2, 3, 4], "b": [2, 4, 6, 8], "c": [4, 3, 2, 1]})
    result = correlation_matrix(df, ["a", "b", "c"])
    assert result.loc["a", "b"] == 1.0
    assert result.loc["a", "c"] < 0


def test_correlation_with_target_ranks_by_absolute_strength():
    df = pd.DataFrame({
        "strong_positive": [1, 2, 3, 4, 5],
        "weak": [3, 1, 4, 1, 5],
        "target": [1, 2, 3, 4, 5],
    })
    result = correlation_with_target(df, ["strong_positive", "weak"], "target")
    assert result.iloc[0]["feature"] == "strong_positive"
    assert result.iloc[0]["pearson_r"] > 0.9


def test_compute_vif_detects_collinearity():
    x1 = _rng.normal(0, 1, 100)
    df = pd.DataFrame({
        "x1": x1,
        "x2": x1 * 2 + _rng.normal(0, 0.01, 100),  # تقریباً کاملاً هم‌خط با x1
        "x3": _rng.normal(0, 1, 100),  # مستقل
    })
    result = compute_vif(df, ["x1", "x2", "x3"])
    vif_x1 = result[result["feature"] == "x1"]["vif"].iloc[0]
    vif_x3 = result[result["feature"] == "x3"]["vif"].iloc[0]
    assert vif_x1 > vif_x3
