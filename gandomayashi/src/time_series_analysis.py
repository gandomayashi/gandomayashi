"""Time-series analysis: rating/sentiment/aspect trends over review dates,
rolling averages, trend-significance tests (linear regression, Mann-Kendall,
Sen's slope), recent-vs-prior period comparisons, named event-period
before/after analysis, and emerging/declining aspect detection.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pymannkendall as mk
from scipy import stats

from src.config import MIN_REVIEWS_PER_PERIOD, get_settings, setup_logging

logger = setup_logging()


def build_rating_trend_table(df: pd.DataFrame, rating_column: str, date_column: str = "date_flown_parsed",
                              freq: str = "M", group_column: str | None = None,
                              min_reviews: int = MIN_REVIEWS_PER_PERIOD) -> pd.DataFrame:
    """میانگین/میانه یک ستون امتیازی را به تفکیک دوره (و اختیاراً گروه، مثلاً
    ایرلاین) می‌سازد، به‌همراه میانگین متحرک ۳/۶/۱۲ دوره‌ای."""
    if date_column not in df.columns or rating_column not in df.columns:
        return pd.DataFrame()

    work = df.dropna(subset=[date_column]).copy()
    work["period"] = pd.to_datetime(work[date_column]).dt.to_period(freq)

    group_keys = ["period"] if group_column is None else [group_column, "period"]
    grouped = work.groupby(group_keys)[rating_column].agg(["count", "mean", "median", "std"]).reset_index()
    grouped = grouped.rename(columns={"count": "n_reviews", "mean": "avg_rating", "median": "median_rating"})
    grouped = grouped[grouped["n_reviews"] >= min_reviews].reset_index(drop=True)

    if grouped.empty:
        return grouped

    # نکته: از groupby(...).apply(...) استفاده نمی‌شود چون در pandas>=2.2 ستون
    # گروه‌بندی از دیتافریم ورودی apply حذف می‌شود (و include_groups=True در
    # pandas 3 کاملاً حذف شده)؛ در عوض groupby(...).transform() که مستقل از
    # این تغییر رفتار است استفاده می‌شود.
    if group_column:
        grouped = grouped.sort_values([group_column, "period"]).reset_index(drop=True)
        rolling_source = grouped.groupby(group_column)["avg_rating"]
    else:
        grouped = grouped.sort_values("period").reset_index(drop=True)
        rolling_source = grouped["avg_rating"]

    for window in (3, 6, 12):
        if group_column:
            grouped[f"rolling_avg_{window}"] = rolling_source.transform(
                lambda s, w=window: s.rolling(w, min_periods=1).mean()
            ).round(3)
        else:
            grouped[f"rolling_avg_{window}"] = rolling_source.rolling(window, min_periods=1).mean().round(3)

    grouped["period"] = grouped["period"].astype(str)
    for col in ("avg_rating", "median_rating", "std"):
        grouped[col] = grouped[col].round(3)

    sort_keys = [group_column, "period"] if group_column else ["period"]
    return grouped.sort_values(sort_keys).reset_index(drop=True)


def build_sentiment_trend_table(df: pd.DataFrame, date_column: str = "date_flown_parsed", freq: str = "M",
                                 group_column: str | None = None, min_reviews: int = MIN_REVIEWS_PER_PERIOD) -> pd.DataFrame:
    """درصد نظرات مثبت/منفی/ترکیبی/خنثی و میانگین sentiment_score را به تفکیک دوره می‌سازد."""
    if date_column not in df.columns or "sentiment_label" not in df.columns:
        return pd.DataFrame()

    work = df.dropna(subset=[date_column]).copy()
    work["period"] = pd.to_datetime(work[date_column]).dt.to_period(freq)
    group_keys = ["period"] if group_column is None else [group_column, "period"]

    def _summarize(group: pd.DataFrame) -> pd.Series:
        n = len(group)
        counts = group["sentiment_label"].value_counts()
        return pd.Series({
            "n_reviews": n,
            "pct_positive": round(100 * counts.get("positive", 0) / n, 2),
            "pct_negative": round(100 * counts.get("negative", 0) / n, 2),
            "pct_mixed": round(100 * counts.get("mixed", 0) / n, 2),
            "pct_neutral": round(100 * counts.get("neutral", 0) / n, 2),
            "avg_sentiment_score": round(group["sentiment_score"].mean(), 3) if "sentiment_score" in group.columns else np.nan,
            "n_complaints": int(counts.get("negative", 0)),
            "n_praises": int(counts.get("positive", 0)),
        })

    result = work.groupby(group_keys, group_keys=False).apply(_summarize, include_groups=False).reset_index()
    result = result[result["n_reviews"] >= min_reviews].reset_index(drop=True)
    if not result.empty:
        result["period"] = result["period"].astype(str)
    return result


def build_aspect_trend_table(aspects_df: pd.DataFrame, date_column: str = "date_flown", freq: str = "M",
                              min_mentions: int = MIN_REVIEWS_PER_PERIOD) -> pd.DataFrame:
    """فراوانی/سهم/احساس هر جنبه را به تفکیک دوره‌ی زمانی می‌سازد (از خروجی
    long-format مرحله ۶، که ستون تاریخ را با خودش دارد)."""
    if aspects_df.empty or date_column not in aspects_df.columns:
        return pd.DataFrame()

    work = aspects_df.dropna(subset=[date_column]).copy()
    work["period"] = pd.to_datetime(work[date_column]).dt.to_period(freq)

    total_per_period = work.groupby("period").size().rename("total_mentions_all_aspects")

    grouped = work.groupby(["period", "aspect"]).agg(
        mention_count=("aspect", "size"),
        positive_count=("aspect_sentiment_label", lambda s: (s == "positive").sum()),
        negative_count=("aspect_sentiment_label", lambda s: (s == "negative").sum()),
        avg_sentiment_score=("aspect_sentiment_score", "mean"),
    ).reset_index()

    grouped = grouped.merge(total_per_period, on="period")
    grouped["mention_share"] = (grouped["mention_count"] / grouped["total_mentions_all_aspects"]).round(3)
    grouped["positive_share"] = (grouped["positive_count"] / grouped["mention_count"]).round(3)
    grouped["negative_share"] = (grouped["negative_count"] / grouped["mention_count"]).round(3)
    grouped["avg_sentiment_score"] = grouped["avg_sentiment_score"].round(3)

    grouped = grouped[grouped["mention_count"] >= min_mentions].reset_index(drop=True)
    grouped["period"] = grouped["period"].astype(str)
    return grouped.sort_values(["aspect", "period"]).reset_index(drop=True)


def run_trend_test(period_labels: list, values: list[float]) -> dict:
    """آزمون معناداری روند: رگرسیون خطی (قدرت/R) + Mann-Kendall (p-value) +
    Sen's slope (شیب مقاوم به داده‌ی پرت)."""
    values = np.asarray(values, dtype=float)
    n = len(values)

    if n < 4 or np.all(values == values[0]):
        return {
            "trend_slope": np.nan, "trend_p_value": np.nan, "trend_direction": "Insufficient Data",
            "trend_strength": np.nan,
            "trend_start": period_labels[0] if len(period_labels) else None,
            "trend_end": period_labels[-1] if len(period_labels) else None,
            "period_count": n,
        }

    x = np.arange(n)
    linreg = stats.linregress(x, values)
    mk_result = mk.original_test(values)

    p_value = float(mk_result.p)
    slope = float(mk_result.slope)

    if p_value >= 0.05:
        direction = "Stable"
    else:
        strong = abs(slope) > (np.std(values) * 0.5 if np.std(values) > 0 else 0)
        if slope > 0:
            direction = "Strong Improvement" if strong else "Improvement"
        else:
            direction = "Strong Decline" if strong else "Decline"

    return {
        "trend_slope": round(slope, 4),
        "trend_p_value": round(p_value, 4),
        "trend_direction": direction,
        "trend_strength": round(abs(float(linreg.rvalue)), 3),
        "trend_start": period_labels[0],
        "trend_end": period_labels[-1],
        "period_count": n,
    }


def build_trend_tests_by_group(trend_table: pd.DataFrame, value_column: str, group_column: str | None = None) -> pd.DataFrame:
    """برای هر گروه (یا کل داده)، آزمون روند را روی ستون مقدار اجرا می‌کند."""
    if trend_table.empty:
        return pd.DataFrame()

    rows = []
    if group_column:
        for group_value, group_df in trend_table.groupby(group_column):
            group_df = group_df.sort_values("period")
            result = run_trend_test(group_df["period"].tolist(), group_df[value_column].tolist())
            result[group_column] = group_value
            rows.append(result)
    else:
        sorted_df = trend_table.sort_values("period")
        rows.append(run_trend_test(sorted_df["period"].tolist(), sorted_df[value_column].tolist()))

    return pd.DataFrame(rows)


def compare_recent_vs_prior(df: pd.DataFrame, date_column: str, value_column: str, recent_months: int = 3) -> dict:
    """میانگین N ماه اخیر را با N ماه قبل از آن مقایسه می‌کند."""
    work = df.dropna(subset=[date_column, value_column]).copy()
    if work.empty:
        return {"recent_avg": np.nan, "previous_avg": np.nan, "change": np.nan, "change_pct": np.nan, "recent_n": 0, "previous_n": 0}

    work[date_column] = pd.to_datetime(work[date_column])
    max_date = work[date_column].max()
    recent_start = max_date - pd.DateOffset(months=recent_months)
    previous_start = recent_start - pd.DateOffset(months=recent_months)

    recent = work[work[date_column] > recent_start]
    previous = work[(work[date_column] > previous_start) & (work[date_column] <= recent_start)]

    recent_avg = recent[value_column].mean() if not recent.empty else np.nan
    previous_avg = previous[value_column].mean() if not previous.empty else np.nan
    change = recent_avg - previous_avg if pd.notna(recent_avg) and pd.notna(previous_avg) else np.nan
    change_pct = (change / previous_avg * 100) if pd.notna(change) and previous_avg else np.nan

    return {
        "recent_avg": round(float(recent_avg), 3) if pd.notna(recent_avg) else np.nan,
        "previous_avg": round(float(previous_avg), 3) if pd.notna(previous_avg) else np.nan,
        "change": round(float(change), 3) if pd.notna(change) else np.nan,
        "change_pct": round(float(change_pct), 2) if pd.notna(change_pct) else np.nan,
        "recent_n": len(recent),
        "previous_n": len(previous),
    }


def analyze_event_periods(df: pd.DataFrame, date_column: str, value_column: str) -> pd.DataFrame:
    """میانگین یک شاخص را در دوره‌های رویداد تعریف‌شده در settings.yaml (event_periods) مقایسه می‌کند."""
    event_periods = get_settings().get("event_periods", {})
    if not event_periods or date_column not in df.columns or value_column not in df.columns:
        return pd.DataFrame()

    work = df.dropna(subset=[date_column, value_column]).copy()
    work[date_column] = pd.to_datetime(work[date_column])

    rows = []
    for event_name, bounds in event_periods.items():
        start, end = pd.Timestamp(bounds["start"]), pd.Timestamp(bounds["end"])
        subset = work[(work[date_column] >= start) & (work[date_column] <= end)]
        rows.append({
            "event": event_name,
            "start": start.date(),
            "end": end.date(),
            "n_reviews": len(subset),
            "avg_value": round(float(subset[value_column].mean()), 3) if not subset.empty else np.nan,
        })

    return pd.DataFrame(rows)


def detect_emerging_declining_aspects(aspect_trend_table: pd.DataFrame, recent_periods: int = 3,
                                       change_threshold_pct: float = 20.0) -> pd.DataFrame:
    """جنبه‌هایی که سهم‌شان در دوره‌های اخیر نسبت به دوره‌های قبل محسوس افزایش
    (نوظهور) یا کاهش (در حال کاهش) یافته را شناسایی می‌کند."""
    if aspect_trend_table.empty:
        return pd.DataFrame()

    rows = []
    for aspect, group in aspect_trend_table.groupby("aspect"):
        group = group.sort_values("period")
        if len(group) < recent_periods * 2:
            continue

        recent = group.tail(recent_periods)["mention_share"].mean()
        prior = group.iloc[-(recent_periods * 2): -recent_periods]["mention_share"].mean()

        if not prior or pd.isna(prior):
            continue

        change_pct = (recent - prior) / prior * 100
        if abs(change_pct) < change_threshold_pct:
            status = "Stable"
        elif change_pct > 0:
            status = "Emerging"
        else:
            status = "Declining"

        rows.append({
            "aspect": aspect,
            "recent_share": round(float(recent), 4),
            "prior_share": round(float(prior), 4),
            "change_pct": round(float(change_pct), 1),
            "status": status,
        })

    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values("change_pct", ascending=False).reset_index(drop=True)


if __name__ == "__main__":
    dates = pd.date_range("2022-01-01", periods=24, freq="MS")
    ratings = [2.5 + 0.08 * i + np.random.default_rng(i).normal(0, 0.15) for i in range(24)]
    df = pd.DataFrame({"date_flown_parsed": dates, "seat_comfort": ratings})

    trend_table = build_rating_trend_table(df, "seat_comfort", min_reviews=1)
    print(trend_table.to_string(index=False))

    test_result = run_trend_test(trend_table["period"].tolist(), trend_table["avg_rating"].tolist())
    print("\nTrend test:", test_result)
