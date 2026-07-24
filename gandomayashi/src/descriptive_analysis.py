"""Descriptive statistics for rating columns at multiple aggregation levels:
overall market, per airline, per traveller type, per seat type, per year,
per quarter, and per month (only periods with enough reviews).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from src.config import MIN_REVIEWS_PER_PERIOD, RATING_COLUMNS, setup_logging

logger = setup_logging()

_EMPTY_STATS = {
    "n_valid": 0, "n_missing": 0, "coverage_pct": 0.0,
    "mean": np.nan, "median": np.nan, "std": np.nan, "min": np.nan, "max": np.nan,
    "q1": np.nan, "q3": np.nan, "iqr": np.nan, "cv": np.nan,
    "ci_95_low": np.nan, "ci_95_high": np.nan,
    "pct_rating_1": np.nan, "pct_rating_2": np.nan, "pct_rating_3": np.nan,
    "pct_rating_4": np.nan, "pct_rating_5": np.nan,
    "pct_low": np.nan, "pct_mid": np.nan, "pct_high": np.nan,
}


def _confidence_interval_95(values: pd.Series) -> tuple[float, float]:
    n = len(values)
    if n < 2:
        return (np.nan, np.nan)
    mean = values.mean()
    sem = values.std(ddof=1) / np.sqrt(n)
    margin = stats.t.ppf(0.975, df=n - 1) * sem
    return (round(float(mean - margin), 3), round(float(mean + margin), 3))


def describe_one_column(series: pd.Series) -> dict:
    """آمار توصیفی کامل یک ستون امتیازی عددی را محاسبه می‌کند."""
    valid = series.dropna()
    n_valid = len(valid)
    n_total = len(series)

    if n_valid == 0:
        return {**_EMPTY_STATS, "n_missing": n_total}

    mean = float(valid.mean())
    std = float(valid.std(ddof=1)) if n_valid > 1 else 0.0
    q1, q3 = float(valid.quantile(0.25)), float(valid.quantile(0.75))
    ci_low, ci_high = _confidence_interval_95(valid)

    rating_pct = (valid.round().value_counts(normalize=True) * 100)

    def pct(value: int) -> float:
        return round(float(rating_pct.get(value, 0.0)), 2)

    return {
        "n_valid": n_valid,
        "n_missing": n_total - n_valid,
        "coverage_pct": round(100 * n_valid / n_total, 2) if n_total else 0.0,
        "mean": round(mean, 3),
        "median": round(float(valid.median()), 3),
        "std": round(std, 3),
        "min": float(valid.min()),
        "max": float(valid.max()),
        "q1": q1,
        "q3": q3,
        "iqr": round(q3 - q1, 3),
        "cv": round(std / mean, 3) if mean else np.nan,
        "ci_95_low": ci_low,
        "ci_95_high": ci_high,
        "pct_rating_1": pct(1), "pct_rating_2": pct(2), "pct_rating_3": pct(3),
        "pct_rating_4": pct(4), "pct_rating_5": pct(5),
        "pct_low": round(pct(1) + pct(2), 2),
        "pct_mid": pct(3),
        "pct_high": round(pct(4) + pct(5), 2),
    }


def describe_ratings(df: pd.DataFrame, rating_columns: list[str] | None = None,
                      group_columns: list[str] | None = None) -> pd.DataFrame:
    """آمار توصیفی هر ستون امتیازی را به تفکیک گروه می‌سازد (کل بازار اگر group_columns خالی باشد)."""
    rating_columns = rating_columns or [c for c in RATING_COLUMNS if c in df.columns]
    if not rating_columns:
        return pd.DataFrame()

    rows: list[dict] = []

    if not group_columns:
        for column in rating_columns:
            stats_dict = describe_one_column(df[column]) if column in df.columns else dict(_EMPTY_STATS)
            rows.append({"group": "کل بازار", "rating_column": column, **stats_dict})
        return pd.DataFrame(rows)

    for group_keys, group_df in df.groupby(group_columns, dropna=False):
        if not isinstance(group_keys, tuple):
            group_keys = (group_keys,)
        group_label = ", ".join(str(k) for k in group_keys)

        for column in rating_columns:
            stats_dict = describe_one_column(group_df[column]) if column in group_df.columns else dict(_EMPTY_STATS)
            row = dict(zip(group_columns, group_keys))
            row.update({"group": group_label, "rating_column": column, **stats_dict})
            rows.append(row)

    return pd.DataFrame(rows)


def build_descriptive_report(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """آمار توصیفی را در همه‌ی سطوح لازم می‌سازد: بازار، ایرلاین، نوع مسافر،
    نوع صندلی، سال، فصل، و ماه (فقط دوره‌های با نمونه‌ی کافی)."""
    rating_columns = [c for c in RATING_COLUMNS if c in df.columns]
    for extra in ("composite_score_simple", "composite_score_weighted"):
        if extra in df.columns:
            rating_columns.append(extra)

    report: dict[str, pd.DataFrame] = {
        "market": describe_ratings(df, rating_columns, None),
    }

    level_columns = {
        "by_airline": "airline_name",
        "by_traveller_type": "type_of_traveller",
        "by_seat_type": "seat_type",
        "by_year": "flight_year",
        "by_quarter": "flight_year_quarter",
    }
    for level_name, group_column in level_columns.items():
        report[level_name] = describe_ratings(df, rating_columns, [group_column]) if group_column in df.columns else pd.DataFrame()

    if "flight_year_month" in df.columns:
        monthly = describe_ratings(df, rating_columns, ["flight_year_month"])
        report["by_month"] = (
            monthly[monthly["n_valid"] >= MIN_REVIEWS_PER_PERIOD].reset_index(drop=True)
            if not monthly.empty else monthly
        )

    logger.info("گزارش توصیفی در %d سطح ساخته شد.", len(report))
    return report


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
        report = build_descriptive_report(cleaned_df)
        for level, frame in report.items():
            print(f"\n=== {level} ({len(frame)} ردیف) ===")
            print(frame.head(5).to_string(index=False))
