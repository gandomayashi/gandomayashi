"""Satisfaction/recommendation driver analysis: which features most influence
overall_rating (regression) or recommended (classification).

Uses a held-out test set, 5-fold cross-validation, and permutation importance
(not just in-sample coefficients/feature_importances_, which can overstate
the effect of high-cardinality categorical features) to avoid overclaiming.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Lasso, LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, r2_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import setup_logging

logger = setup_logging()

_MIN_ROWS = 30

_REGRESSORS = {
    "linear": LinearRegression,
    "ridge": lambda random_state: Ridge(random_state=random_state),
    "lasso": lambda random_state: Lasso(random_state=random_state),
    "random_forest": lambda random_state: RandomForestRegressor(n_estimators=200, random_state=random_state),
    "gradient_boosting": lambda random_state: GradientBoostingRegressor(random_state=random_state),
}

_CLASSIFIERS = {
    "logistic": lambda random_state: LogisticRegression(max_iter=1000, random_state=random_state),
    "random_forest": lambda random_state: RandomForestClassifier(n_estimators=200, random_state=random_state),
    "gradient_boosting": lambda random_state: GradientBoostingClassifier(random_state=random_state),
}


def _split_feature_types(df: pd.DataFrame, feature_columns: list[str]) -> tuple[list[str], list[str]]:
    numeric_features = [c for c in feature_columns if pd.api.types.is_numeric_dtype(df[c])]
    categorical_features = [c for c in feature_columns if c not in numeric_features]
    return numeric_features, categorical_features


def _build_preprocessor(numeric_features: list[str], categorical_features: list[str]) -> ColumnTransformer:
    transformers = []
    if numeric_features:
        transformers.append(("num", StandardScaler(), numeric_features))
    if categorical_features:
        transformers.append(("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features))
    return ColumnTransformer(transformers)


def run_regression_drivers(df: pd.DataFrame, target_column: str, feature_columns: list[str],
                            model_name: str = "random_forest", test_size: float = 0.25,
                            random_state: int = 42) -> dict:
    """محرک‌های یک هدف عددی (مثلاً overall_rating) را با رگرسیون پیدا می‌کند."""
    if model_name not in _REGRESSORS:
        raise ValueError(f"مدل ناشناخته: {model_name}. گزینه‌ها: {list(_REGRESSORS)}")

    columns = [c for c in feature_columns if c in df.columns]
    work = df[columns + [target_column]].dropna()
    if len(work) < _MIN_ROWS:
        logger.warning("داده‌ی کافی برای تحلیل محرک رگرسیونی وجود ندارد (%d ردیف).", len(work))
        return {}

    numeric_features, categorical_features = _split_feature_types(work, columns)
    X, y = work[columns], work[target_column]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=random_state)

    preprocessor = _build_preprocessor(numeric_features, categorical_features)
    model = _REGRESSORS[model_name](random_state) if model_name != "linear" else _REGRESSORS[model_name]()
    pipeline = Pipeline([("preprocessor", preprocessor), ("model", model)])
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    cv_scores = cross_val_score(pipeline, X, y, cv=min(5, len(work) // 10 or 2), scoring="r2")

    perm_result = permutation_importance(pipeline, X_test, y_test, n_repeats=10, random_state=random_state)
    importance_df = pd.DataFrame({
        "feature": columns,
        "permutation_importance": perm_result.importances_mean.round(4),
        "importance_std": perm_result.importances_std.round(4),
    }).sort_values("permutation_importance", ascending=False).reset_index(drop=True)

    logger.info("تحلیل محرک رگرسیونی (%s) روی «%s»: test R2=%.3f", model_name, target_column, r2_score(y_test, y_pred))

    return {
        "model_name": model_name,
        "target": target_column,
        "test_r2": round(float(r2_score(y_test, y_pred)), 3),
        "test_mae": round(float(mean_absolute_error(y_test, y_pred)), 3),
        "cv_r2_mean": round(float(cv_scores.mean()), 3),
        "cv_r2_std": round(float(cv_scores.std()), 3),
        "n_train": len(X_train),
        "n_test": len(X_test),
        "feature_importance": importance_df,
    }


def run_classification_drivers(df: pd.DataFrame, target_column: str, feature_columns: list[str],
                                model_name: str = "random_forest", test_size: float = 0.25,
                                random_state: int = 42) -> dict:
    """محرک‌های یک هدف دوتایی (مثلاً recommended: بله/خیر) را با طبقه‌بندی پیدا می‌کند."""
    if model_name not in _CLASSIFIERS:
        raise ValueError(f"مدل ناشناخته: {model_name}. گزینه‌ها: {list(_CLASSIFIERS)}")

    columns = [c for c in feature_columns if c in df.columns]
    work = df[columns + [target_column]].dropna()
    if len(work) < _MIN_ROWS or work[target_column].nunique() < 2:
        logger.warning("داده‌ی کافی/تنوع کلاس برای تحلیل محرک طبقه‌بندی وجود ندارد (%d ردیف).", len(work))
        return {}

    numeric_features, categorical_features = _split_feature_types(work, columns)
    X, y = work[columns], work[target_column]

    class_counts = y.value_counts()
    stratify = y if class_counts.min() >= 2 else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=stratify,
    )

    preprocessor = _build_preprocessor(numeric_features, categorical_features)
    model = _CLASSIFIERS[model_name](random_state)
    pipeline = Pipeline([("preprocessor", preprocessor), ("model", model)])
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    cv_scores = cross_val_score(pipeline, X, y, cv=min(5, class_counts.min()), scoring="f1_weighted")

    perm_result = permutation_importance(pipeline, X_test, y_test, n_repeats=10, random_state=random_state)
    importance_df = pd.DataFrame({
        "feature": columns,
        "permutation_importance": perm_result.importances_mean.round(4),
        "importance_std": perm_result.importances_std.round(4),
    }).sort_values("permutation_importance", ascending=False).reset_index(drop=True)

    logger.info("تحلیل محرک طبقه‌بندی (%s) روی «%s»: test accuracy=%.3f", model_name, target_column, accuracy_score(y_test, y_pred))

    return {
        "model_name": model_name,
        "target": target_column,
        "test_accuracy": round(float(accuracy_score(y_test, y_pred)), 3),
        "test_f1_weighted": round(float(f1_score(y_test, y_pred, average="weighted")), 3),
        "cv_f1_mean": round(float(cv_scores.mean()), 3),
        "cv_f1_std": round(float(cv_scores.std()), 3),
        "n_train": len(X_train),
        "n_test": len(X_test),
        "feature_importance": importance_df,
    }


if __name__ == "__main__":
    rng = np.random.default_rng(42)
    n = 300
    strong_driver = rng.normal(0, 1, n)
    noise_feature = rng.normal(0, 1, n)
    target = 3.0 + 1.5 * strong_driver + rng.normal(0, 0.3, n)

    df = pd.DataFrame({"strong_driver": strong_driver, "noise_feature": noise_feature, "overall_rating": target})
    result = run_regression_drivers(df, "overall_rating", ["strong_driver", "noise_feature"], model_name="random_forest")

    print(f"test_r2={result['test_r2']}, cv_r2_mean={result['cv_r2_mean']}")
    print(result["feature_importance"].to_string(index=False))
