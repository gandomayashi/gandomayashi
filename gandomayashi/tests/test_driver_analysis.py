"""Tests for src/driver_analysis.py"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.driver_analysis import run_classification_drivers, run_regression_drivers

_rng = np.random.default_rng(42)


def _regression_dataset(n: int = 300):
    strong_driver = _rng.normal(0, 1, n)
    noise_feature = _rng.normal(0, 1, n)
    target = 3.0 + 1.5 * strong_driver + _rng.normal(0, 0.3, n)
    return pd.DataFrame({"strong_driver": strong_driver, "noise_feature": noise_feature, "overall_rating": target})


def test_run_regression_drivers_identifies_strong_driver_over_noise():
    df = _regression_dataset()
    result = run_regression_drivers(df, "overall_rating", ["strong_driver", "noise_feature"], model_name="random_forest")

    assert result["test_r2"] > 0.7
    top_feature = result["feature_importance"].iloc[0]["feature"]
    assert top_feature == "strong_driver"


def test_run_regression_drivers_handles_categorical_features():
    df = _regression_dataset()
    df["seat_type"] = _rng.choice(["Economy Class", "Business Class"], len(df))
    result = run_regression_drivers(df, "overall_rating", ["strong_driver", "seat_type"], model_name="random_forest")
    assert result["test_r2"] > 0.5
    assert set(result["feature_importance"]["feature"]) == {"strong_driver", "seat_type"}


def test_run_regression_drivers_insufficient_data_returns_empty_dict():
    df = _regression_dataset(n=10)
    result = run_regression_drivers(df, "overall_rating", ["strong_driver"])
    assert result == {}


def test_run_regression_drivers_invalid_model_name_raises():
    df = _regression_dataset()
    try:
        run_regression_drivers(df, "overall_rating", ["strong_driver"], model_name="not_a_real_model")
        assert False, "باید ValueError بدهد"
    except ValueError:
        pass


def _classification_dataset(n: int = 300):
    strong_driver = _rng.normal(0, 1, n)
    noise_feature = _rng.normal(0, 1, n)
    prob = 1 / (1 + np.exp(-2 * strong_driver))
    target = (_rng.random(n) < prob).astype(int)
    return pd.DataFrame({"strong_driver": strong_driver, "noise_feature": noise_feature, "recommended": target})


def test_run_classification_drivers_identifies_strong_driver():
    df = _classification_dataset()
    result = run_classification_drivers(df, "recommended", ["strong_driver", "noise_feature"], model_name="random_forest")

    assert result["test_accuracy"] > 0.5
    top_feature = result["feature_importance"].iloc[0]["feature"]
    assert top_feature == "strong_driver"


def test_run_classification_drivers_single_class_returns_empty_dict():
    df = pd.DataFrame({"x": _rng.normal(0, 1, 50), "recommended": [1] * 50})
    result = run_classification_drivers(df, "recommended", ["x"])
    assert result == {}
