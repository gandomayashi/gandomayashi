"""Time-based trend analysis: monthly/quarterly/yearly aggregation, rolling
averages, and per-period aspect/keyword trends, for each airline and for the
whole market.
"""

from __future__ import annotations

from collections import Counter

import numpy as np
import pandas as pd

from src.config import Settings
from src.utils import as_token_list, get_logger

MARKET_LABEL = "Market (All Airlines)"


def add_time_columns(df: pd.DataFrame, settings: Settings) -> pd.DataFrame:
    """Add flight_year, flight_month, flight_quarter, flight_year_month
    derived from the (already-parsed) date column."""
    date_col = settings.date_column if settings.date_column in df.columns else "date_flown"
    df = df.copy()
    dt = pd.to_datetime(df[date_col], errors="coerce")
    df["flight_year"] = dt.dt.year
    df["flight_month"] = dt.dt.month
    df["flight_quarter"] = dt.dt.to_period("Q").astype(str).where(dt.notna(), np.nan)
    df["flight_year_month"] = dt.dt.to_period("M").astype(str).where(dt.notna(), np.nan)
    return df


def _aggregate_one_group(sub: pd.DataFrame, settings: Settings) -> dict:
    n = len(sub)
    row: dict = {"n_reviews": n}
    if "sentiment_label" in sub.columns:
        for label in ("positive", "negative", "neutral"):
            row[f"pct_{label}"] = round(100 * (sub["sentiment_label"] == label).sum() / n, 2) if n else 0.0
        row["avg_sentiment_score"] = round(sub["sentiment_score"].mean(), 4) if "sentiment_score" in sub else np.nan
    for col in settings.rating_columns:
        if col in sub.columns:
            row[f"avg_{col}"] = round(pd.to_numeric(sub[col], errors="coerce").mean(), 3)
    if "service_average_score" in sub.columns:
        row["avg_service_average_score"] = round(sub["service_average_score"].mean(), 3)
    row["low_sample_warning"] = n < settings.min_reviews_per_period
    return row


def time_series_metrics(
    df: pd.DataFrame,
    settings: Settings,
    period_col: str,
    group_col: str = "airline_name",
    include_market: bool = True,
) -> pd.DataFrame:
    """One row per (group, period) with review counts, sentiment mix,
    average ratings and a low-sample-size warning flag."""
    data = df.dropna(subset=[period_col])
    rows = []
    for (group_val, period_val), sub in data.groupby([group_col, period_col]):
        row = {group_col: group_val, period_col: period_val}
        row.update(_aggregate_one_group(sub, settings))
        rows.append(row)

    if include_market:
        for period_val, sub in data.groupby(period_col):
            row = {group_col: MARKET_LABEL, period_col: period_val}
            row.update(_aggregate_one_group(sub, settings))
            rows.append(row)

    result = pd.DataFrame(rows)
    if not result.empty:
        result = result.sort_values([group_col, period_col]).reset_index(drop=True)
    return result


def aspect_time_series(
    aspect_df: pd.DataFrame, period_col: str, group_col: str = "airline_name", include_market: bool = True
) -> pd.DataFrame:
    """Per (group, period, aspect): mention counts and positive/negative share."""
    if aspect_df.empty or period_col not in aspect_df.columns:
        return pd.DataFrame()

    def _agg(keys, group):
        n = len(group)
        n_pos = int((group["sentiment_label"] == "positive").sum())
        n_neg = int((group["sentiment_label"] == "negative").sum())
        return {
            "n_mentions": n,
            "pct_positive": round(100 * n_pos / n, 2) if n else 0.0,
            "pct_negative": round(100 * n_neg / n, 2) if n else 0.0,
        }

    data = aspect_df.dropna(subset=[period_col])
    rows = []
    for (group_val, period_val, aspect), group in data.groupby([group_col, period_col, "aspect"]):
        row = {group_col: group_val, period_col: period_val, "aspect": aspect}
        row.update(_agg((group_val, period_val, aspect), group))
        rows.append(row)

    if include_market:
        for (period_val, aspect), group in data.groupby([period_col, "aspect"]):
            row = {group_col: MARKET_LABEL, period_col: period_val, "aspect": aspect}
            row.update(_agg((period_val, aspect), group))
            rows.append(row)

    result = pd.DataFrame(rows)
    if not result.empty:
        result = result.sort_values([group_col, period_col, "aspect"]).reset_index(drop=True)
    return result


def top_words_per_period(
    df: pd.DataFrame, period_col: str, group_col: str = "airline_name", top_n: int = 10
) -> pd.DataFrame:
    """Most frequent lemmatized words per (group, period), used for
    'most frequent words per period' trend tables."""
    if "comment_filtered_lemmas" not in df.columns or period_col not in df.columns:
        return pd.DataFrame()

    rows = []
    for (group_val, period_val), sub in df.dropna(subset=[period_col]).groupby([group_col, period_col]):
        counter: Counter[str] = Counter()
        for lemmas in sub["comment_filtered_lemmas"]:
            counter.update(as_token_list(lemmas))
        for rank, (word, count) in enumerate(counter.most_common(top_n), start=1):
            rows.append({group_col: group_val, period_col: period_val, "rank": rank, "word": word, "count": count})
    return pd.DataFrame(rows)


def top_complaints_per_period(
    aspect_df: pd.DataFrame, period_col: str, group_col: str = "airline_name", top_n: int = 5
) -> pd.DataFrame:
    """Most frequent negative matched phrases per (group, period)."""
    if aspect_df.empty or period_col not in aspect_df.columns:
        return pd.DataFrame()

    negative = aspect_df[(aspect_df["sentiment_label"] == "negative") & aspect_df[period_col].notna()]
    rows = []
    for (group_val, period_val), sub in negative.groupby([group_col, period_col]):
        counts = sub["matched_phrase"].replace("", np.nan).dropna().value_counts().head(top_n)
        for rank, (phrase, count) in enumerate(counts.items(), start=1):
            rows.append({group_col: group_val, period_col: period_val, "rank": rank, "complaint": phrase, "count": int(count)})
    return pd.DataFrame(rows)


def add_rolling_averages(
    period_metrics: pd.DataFrame, settings: Settings, period_col: str, group_col: str = "airline_name"
) -> pd.DataFrame:
    """Add N-month rolling averages (per settings.rolling_windows) of
    pct_positive, pct_negative, avg_sentiment_score and avg_service_average_score."""
    if period_metrics.empty:
        return period_metrics

    value_cols = [
        c
        for c in ("pct_positive", "pct_negative", "pct_neutral", "avg_sentiment_score", "avg_service_average_score")
        if c in period_metrics.columns
    ]
    result = period_metrics.sort_values([group_col, period_col]).copy()
    for window in settings.rolling_windows:
        for col in value_cols:
            result[f"{col}_rolling_{window}m"] = result.groupby(group_col)[col].transform(
                lambda s: s.rolling(window=window, min_periods=1).mean()
            )
    return result


def run_time_analysis(df: pd.DataFrame, aspect_df: pd.DataFrame, settings: Settings) -> dict[str, pd.DataFrame]:
    """Convenience entry point: builds monthly/quarterly/yearly tables (with
    rolling averages on the monthly table) plus per-period keyword/complaint
    trend tables."""
    logger = get_logger()
    df = add_time_columns(df, settings)
    if not aspect_df.empty:
        aspect_df = aspect_df.copy()
        aspect_df = add_time_columns(aspect_df, settings)

    monthly = time_series_metrics(df, settings, "flight_year_month")
    monthly = add_rolling_averages(monthly, settings, "flight_year_month")
    quarterly = time_series_metrics(df, settings, "flight_quarter")
    yearly = time_series_metrics(df, settings, "flight_year")

    result = {
        "monthly_trends": monthly,
        "quarterly_trends": quarterly,
        "yearly_trends": yearly,
        "monthly_aspect_trends": aspect_time_series(aspect_df, "flight_year_month"),
        "monthly_top_words": top_words_per_period(df, "flight_year_month"),
        "monthly_top_complaints": top_complaints_per_period(aspect_df, "flight_year_month"),
    }
    logger.info("Time-series analysis complete: %d monthly rows", len(monthly))
    return result
