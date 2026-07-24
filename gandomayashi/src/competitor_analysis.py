"""Competitor benchmarking: a service-consistency score, competitive gaps
(vs market/best/top-3/nearest competitor), and the two 2x2 matrices used in
competitor reporting -- performance-trend and importance-performance.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import setup_logging

logger = setup_logging()


def compute_service_consistency_score(df: pd.DataFrame, value_column: str, group_column: str = "airline_name") -> pd.DataFrame:
    """شاخص ثبات کیفیت (۰ تا ۱۰۰) هر گروه: عدد بالاتر یعنی ثبات بیشتر (نوسان کمتر).

    بر اساس رتبه‌ی نسبیِ ضریب تغییرات (CV) و IQR در میان همه‌ی گروه‌ها (نه یک
    آستانه‌ی مطلق)، چون «ثبات» مفهومی مقایسه‌ای بین رقباست.
    """
    rows = []
    for name, group in df.groupby(group_column):
        values = group[value_column].dropna()
        if len(values) < 2:
            continue
        mean, std = values.mean(), values.std(ddof=1)
        cv = std / mean if mean else np.nan
        iqr = values.quantile(0.75) - values.quantile(0.25)
        rows.append({group_column: name, "cv": round(float(cv), 4), "iqr": round(float(iqr), 4), "n": len(values)})

    result = pd.DataFrame(rows)
    if result.empty:
        return result

    raw_instability = result["cv"].rank(pct=True) * 0.6 + result["iqr"].rank(pct=True) * 0.4
    result["service_consistency_score"] = ((1 - raw_instability) * 100).round(1)

    return result.sort_values("service_consistency_score", ascending=False).reset_index(drop=True)


def compute_competitive_gaps(summary_df: pd.DataFrame, score_column: str, group_column: str = "airline_name") -> pd.DataFrame:
    """gap_from_market / gap_from_best / gap_from_top3 / gap_from_nearest_competitor
    و برچسب موقعیت رقابتی را محاسبه می‌کند.

    ``summary_df`` باید یک ردیف به ازای هر گروه با ستون ``score_column`` داشته باشد.
    """
    df = summary_df[[group_column, score_column]].dropna().copy()
    if df.empty:
        return df

    market_mean = df[score_column].mean()
    sorted_scores = df[score_column].sort_values(ascending=False).tolist()
    best_score = sorted_scores[0]
    top3_mean = float(np.mean(sorted_scores[:3]))

    def _nearest_competitor_gap(row_score: float) -> float:
        others = [s for s in sorted_scores if s != row_score]
        if not others:
            return np.nan
        nearest = min(others, key=lambda s: abs(s - row_score))
        return row_score - nearest

    df["gap_from_market"] = (df[score_column] - market_mean).round(3)
    df["gap_from_best"] = (df[score_column] - best_score).round(3)
    df["gap_from_top3"] = (df[score_column] - top3_mean).round(3)
    df["gap_from_nearest_competitor"] = df[score_column].apply(_nearest_competitor_gap).round(3)

    reference = abs(market_mean) if market_mean else 1.0

    def _label(gap_from_market: float) -> str:
        if gap_from_market >= reference * 0.15:
            return "Market Leader"
        if gap_from_market > 0:
            return "Above Market"
        if gap_from_market > -reference * 0.10:
            return "At Market Level"
        if gap_from_market > -reference * 0.30:
            return "Below Market"
        return "Critical Weakness"

    df["competitive_position"] = df["gap_from_market"].apply(_label)
    return df.sort_values(score_column, ascending=False).reset_index(drop=True)


def build_performance_trend_matrix(performance_df: pd.DataFrame, trend_df: pd.DataFrame,
                                    group_column: str = "airline_name", performance_column: str = "bayesian_score",
                                    trend_column: str = "trend_slope", volume_column: str | None = "n_reviews") -> pd.DataFrame:
    """ماتریس عملکرد-روند: هر ایرلاین را بر اساس عملکرد (بالا/پایینِ میانه) و
    جهت روند (بهبود/افت) در یکی از ۴ ناحیه قرار می‌دهد. اندازه‌ی حباب پیشنهادی
    (برای نمودار bubble chart) همان volume_column است."""
    merged = performance_df.merge(trend_df, on=group_column, how="inner")
    if merged.empty:
        return merged

    performance_median = merged[performance_column].median()
    merged["performance_level"] = np.where(merged[performance_column] >= performance_median, "High Performance", "Low Performance")
    merged["trend_level"] = np.where(merged[trend_column] >= 0, "Improving", "Declining")
    merged["quadrant"] = merged["performance_level"] + " - " + merged["trend_level"]

    columns = [group_column, performance_column, trend_column, "quadrant"]
    if volume_column and volume_column in merged.columns:
        columns.insert(1, volume_column)
    return merged[columns]


def build_importance_performance_matrix(aspect_summary_df: pd.DataFrame, importance_column: str = "mention_share",
                                         performance_column: str = "net_score") -> pd.DataFrame:
    """ماتریس اهمیت-عملکرد: هر جنبه را بر اساس اهمیت (فراوانی اشاره، به‌عنوان
    نماینده‌ی اهمیت برای مسافران) و عملکرد (امتیاز خالص احساس) در یکی از ۴
    ناحیه قرار می‌دهد."""
    df = aspect_summary_df.copy()
    if df.empty:
        return df

    importance_median = df[importance_column].median()
    performance_median = df[performance_column].median()

    def _zone(row) -> str:
        high_importance = row[importance_column] >= importance_median
        high_performance = row[performance_column] >= performance_median
        if high_importance and high_performance:
            return "Maintain Strength"
        if high_importance and not high_performance:
            return "Urgent Improvement"
        if not high_importance and high_performance:
            return "Competitive Advantage"
        return "Low Priority"

    df["zone"] = df.apply(_zone, axis=1)
    return df


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    df = pd.DataFrame({
        "airline_name": ["Stable Air"] * 30 + ["Volatile Air"] * 30,
        "rating": np.concatenate([rng.normal(4.0, 0.2, 30), rng.normal(4.0, 1.5, 30)]),
    })
    consistency = compute_service_consistency_score(df, "rating")
    print(consistency.to_string(index=False))
