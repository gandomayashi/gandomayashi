"""Main pipeline entry point for the multi-airline competitor analysis.

Usage:
    python main.py --step all
    python main.py --step all --iranian-airline "Iran Air"
    python main.py --step inspect
    python main.py --sample-size 1000
    python main.py --airlines "Emirates,Qatar Airways"
    python main.py --start-date 2022-01-01 --end-date 2026-12-31
    python main.py --step visualize
    python main.py --step visualize --airlines "Air Arabia"
    python main.py --step visualize --start-date 2022-01-01 --end-date 2026-12-31
    python main.py --step visualize --use-cached-data
    python main.py --step wordclouds
    python main.py --step report

هر --step پیش‌نیازهای خودش را (اگر نتیجه‌ی میانی ذخیره‌شده‌ای در data/interim
نباشد) از ابتدا اجرا می‌کند، تا اجرای مرحله‌ای همیشه امکان‌پذیر باشد. --step
visualize/report/export می‌توانند با --use-cached-data روی داده‌ی از قبل
پردازش‌شده (data/processed/cleaned_reviews.parquet) اجرا شوند تا پایپ‌لاین
سنگین NLP دوباره اجرا نشود.

خروجی این پروژه فقط شامل فایل اکسل، گزارش HTML، نمودارهای تصویری مستقل
(PNG/در صورت تنظیم SVG و PDF)، و ابر کلمات است -- هیچ داشبورد یا رابط کاربری
تعاملی تولید نمی‌شود.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd

from src.aspect_matcher import AspectMatcher
from src.aspect_sentiment import analyze_aspects
from src.chart_exporter import (
    build_executive_summary_folder,
    export_aspect_charts,
    export_competitive_charts,
    export_data_quality_charts,
    export_market_sentiment_trend_chart,
    export_ranking_charts,
    export_rating_charts,
    export_seat_type_charts,
    export_sentiment_charts,
    export_statistical_charts,
    export_strengths_weaknesses_charts,
    export_swot_charts,
    export_time_trend_charts,
    export_topic_modeling_charts,
    export_traveller_type_charts,
)
from src.competitor_analysis import (
    build_importance_performance_matrix,
    build_performance_trend_matrix,
    compute_competitive_gaps,
    compute_service_consistency_score,
)
from src.config import PROJECT_ROOT, RATING_COLUMNS, get_output_folder, setup_logging
from src.data_cleaner import clean_dataset
from src.data_loader import load_all_reviews
from src.data_validator import save_invalid_ratings, validate_ratings
from src.descriptive_analysis import build_descriptive_report
from src.driver_analysis import run_classification_drivers, run_regression_drivers
from src.excel_exporter import export_full_report, flatten_swot_for_excel
from src.keyword_analysis import build_aspect_keyword_report, build_keyword_report, top_ngrams_by_count
from src.language_detection import add_language_columns
from src.rating_analysis import add_composite_scores, build_airline_ranking, build_per_metric_rankings
from src.report_generator import generate_html_report
from src.sentiment_analysis import analyze_sentiment, extract_sentiment_mismatches, validate_sentiment_against_rating
from src.statistical_analysis import compare_groups, correlation_matrix
from src.swot_analysis import build_airline_swot, build_iranian_airline_opportunities
from src.text_preprocessor import preprocess_reviews
from src.time_series_analysis import (
    build_aspect_trend_table,
    build_rating_trend_table,
    build_sentiment_trend_table,
    build_trend_tests_by_group,
    detect_emerging_declining_aspects,
)
from src.topic_modeling import build_topic_model
from src.visualization import freq_dict_from_ngram_table, generate_wordcloud

logger = setup_logging()

STEPS = [
    "inspect", "validate", "clean", "ratings", "sentiment", "aspects", "topics", "trends",
    "competitors", "wordclouds", "visualize", "export", "report", "all",
]
STEP_ORDER = STEPS[:-1]  # بدون "all"

_INTERIM_DIR = PROJECT_ROOT / "data" / "interim"
_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"


def _slug(name: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", str(name).strip().lower()).strip("_")
    return slug or "unknown"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Multi-airline Skytrax competitor analysis pipeline")
    parser.add_argument("--step", default="all", choices=STEPS, help="اجرای یک مرحله‌ی مشخص یا کل پایپ‌لاین (پیش‌فرض: all)")
    parser.add_argument("--input-dir", default=None, help="پوشه‌ی فایل‌های خام (پیش‌فرض: از config/settings.yaml)")
    parser.add_argument("--output-dir", default=None, help="پوشه‌ی خروجی (پیش‌فرض: از config/settings.yaml)")
    parser.add_argument("--sample-size", type=int, default=None, help="فقط این تعداد نظر (تصادفی) پردازش شود")
    parser.add_argument("--airlines", default=None, help="فقط این ایرلاین‌ها (جدا‌شده با کاما) پردازش شوند")
    parser.add_argument("--start-date", default=None, help="فقط نظرات بعد از این تاریخ")
    parser.add_argument("--end-date", default=None, help="فقط نظرات قبل از این تاریخ")
    parser.add_argument("--iranian-airline", default="", help="نام ایرلاین ایرانی برای گزارش فرصت‌ها")
    parser.add_argument("--use-cached-data", action="store_true",
                        help="در visualize/report/export/wordclouds، از data/processed/cleaned_reviews.parquet استفاده کن و پایپ‌لاین NLP را دوباره اجرا نکن")
    return parser.parse_args()


def _save_interim(df: pd.DataFrame, name: str) -> None:
    _INTERIM_DIR.mkdir(parents=True, exist_ok=True)
    df.to_parquet(_INTERIM_DIR / f"{name}.parquet", index=False)


def _load_interim(name: str) -> pd.DataFrame | None:
    path = _INTERIM_DIR / f"{name}.parquet"
    return pd.read_parquet(path) if path.exists() else None


def _load_processed(name: str) -> pd.DataFrame | None:
    path = _PROCESSED_DIR / f"{name}.parquet"
    return pd.read_parquet(path) if path.exists() else None


def _load_full_dataset(args) -> pd.DataFrame:
    """داده‌ی کامل پردازش‌شده (تا سطح احساس) را برمی‌گرداند؛ با --use-cached-data
    از data/processed استفاده می‌کند و پایپ‌لاین NLP سنگین را دوباره اجرا نمی‌کند."""
    if getattr(args, "use_cached_data", False):
        cached = _load_processed("cleaned_reviews")
        if cached is not None:
            logger.info("استفاده از داده‌ی کش‌شده (--use-cached-data)؛ پایپ‌لاین NLP دوباره اجرا نشد.")
            return cached
        logger.warning("داده‌ی کش‌شده پیدا نشد (data/processed/cleaned_reviews.parquet)؛ پایپ‌لاین کامل اجرا می‌شود.")
    return step_sentiment(args)


def _load_full_aspects(args, df: pd.DataFrame) -> pd.DataFrame:
    if getattr(args, "use_cached_data", False):
        cached = _load_processed("aspect_level_reviews")
        if cached is not None:
            return cached
    _, aspects_df = step_aspects(args, df=df)
    return aspects_df


def step_load(args) -> pd.DataFrame:
    df, load_log = load_all_reviews(args.input_dir)
    if df.empty:
        logger.error("هیچ نظری بارگذاری نشد؛ پایپ‌لاین متوقف شد.")
        return df

    if args.airlines:
        wanted = {a.strip() for a in args.airlines.split(",")}
        df = df[df["airline_name"].isin(wanted)].reset_index(drop=True)
    if args.sample_size and len(df) > args.sample_size:
        df = df.sample(args.sample_size, random_state=42).reset_index(drop=True)

    _save_interim(df, "01_loaded")
    _save_interim(load_log, "load_log")
    return df


def step_validate(args) -> pd.DataFrame:
    df = _load_interim("01_loaded")
    if df is None:
        df = step_load(args)
    if df.empty:
        return df

    output_dir = Path(args.output_dir) if args.output_dir else get_output_folder()
    validated_df, invalid_ratings_df = validate_ratings(df)
    save_invalid_ratings(invalid_ratings_df, output_dir)
    _save_interim(validated_df, "02_validated")
    return validated_df


def step_clean(args) -> pd.DataFrame:
    df = _load_interim("02_validated")
    if df is None:
        df = step_validate(args)
    if df.empty:
        return df

    cleaned_df, removal_log_df = clean_dataset(df)

    if args.start_date and "date_flown_parsed" in cleaned_df.columns:
        cleaned_df = cleaned_df[cleaned_df["date_flown_parsed"] >= pd.Timestamp(args.start_date)]
    if args.end_date and "date_flown_parsed" in cleaned_df.columns:
        cleaned_df = cleaned_df[cleaned_df["date_flown_parsed"] <= pd.Timestamp(args.end_date)]

    _save_interim(cleaned_df, "03_cleaned")
    _save_interim(removal_log_df, "removal_log")
    return cleaned_df


def step_ratings(args) -> pd.DataFrame:
    df = _load_interim("03_cleaned")
    if df is None:
        df = step_clean(args)
    if df.empty:
        return df

    scored_df = add_composite_scores(df)
    _save_interim(scored_df, "04_scored")
    return scored_df


def step_sentiment(args) -> pd.DataFrame:
    df = _load_interim("04_scored")
    if df is None:
        df = step_ratings(args)
    if df.empty:
        return df

    processed_df = preprocess_reviews(df)
    lang_df = add_language_columns(processed_df)
    sentiment_df = analyze_sentiment(lang_df)
    validated_sentiment_df = validate_sentiment_against_rating(sentiment_df)

    _save_interim(validated_sentiment_df, "05_sentiment")
    return validated_sentiment_df


def step_aspects(args, df: pd.DataFrame | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    if df is None:
        df = _load_interim("05_sentiment")
        if df is None:
            df = step_sentiment(args)
    if df.empty:
        return df, pd.DataFrame()

    matcher = AspectMatcher()
    aspects_df = analyze_aspects(df, matcher=matcher)

    output_dir = Path(args.output_dir) if args.output_dir else get_output_folder()
    _PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    if not aspects_df.empty:
        aspects_df.to_parquet(_PROCESSED_DIR / "aspect_level_reviews.parquet", index=False)
        output_dir.mkdir(parents=True, exist_ok=True)
        aspects_df.head(500).to_excel(output_dir / "aspect_level_reviews_sample.xlsx", index=False)

    return df, aspects_df


def step_topics(args, df: pd.DataFrame | None = None) -> dict:
    if df is None:
        df = _load_interim("05_sentiment")
        if df is None:
            df = step_sentiment(args)
    if df.empty:
        return {}

    keyword_report = build_keyword_report(df)
    topics_df, topic_assignments_df = build_topic_model(df)
    return {"keyword_report": keyword_report, "topics_df": topics_df, "topic_assignments_df": topic_assignments_df}


def step_wordclouds(args) -> list[Path]:
    """ابر کلمات کل بازار، مثبت/منفی، هر جنبه، هر ایرلاین، و هر دوره‌ی زمانی را می‌سازد."""
    df = _load_full_dataset(args)
    if df.empty:
        print("هیچ داده‌ای برای ابر کلمات پیدا نشد.")
        return []

    aspects_df = _load_full_aspects(args, df)
    output_dir = Path(args.output_dir) if args.output_dir else get_output_folder()
    wc_dir = output_dir / "wordclouds"
    created: list[Path] = []

    if "comment_tokens" in df.columns:
        overall_freq = freq_dict_from_ngram_table(top_ngrams_by_count(df["comment_tokens"], (1, 2), top_n=100))
        if generate_wordcloud(overall_freq, wc_dir / "overall" / "market_overall.png", title="Overall Reviews - Word Cloud"):
            created.append(wc_dir / "overall" / "market_overall.png")

        if "sentiment_label" in df.columns:
            for label, title in (("positive", "Positive Reviews"), ("negative", "Negative Reviews")):
                subset_tokens = df.loc[df["sentiment_label"] == label, "comment_tokens"]
                freq = freq_dict_from_ngram_table(top_ngrams_by_count(subset_tokens, (1, 2), top_n=100))
                path = wc_dir / label / f"market_{label}.png"
                if generate_wordcloud(freq, path, title=f"{title} - Word Cloud"):
                    created.append(path)

        if "airline_name" in df.columns:
            for airline in sorted(df["airline_name"].dropna().unique()):
                tokens = df.loc[df["airline_name"] == airline, "comment_tokens"]
                freq = freq_dict_from_ngram_table(top_ngrams_by_count(tokens, (1, 2), top_n=100))
                path = wc_dir / "airlines" / f"{_slug(airline)}.png"
                if generate_wordcloud(freq, path, title=f"{airline} - Word Cloud", airline_name=airline):
                    created.append(path)

        if "flight_year" in df.columns:
            for year, group in df.dropna(subset=["flight_year"]).groupby("flight_year"):
                freq = freq_dict_from_ngram_table(top_ngrams_by_count(group["comment_tokens"], (1, 2), top_n=100))
                path = wc_dir / "time_periods" / f"{int(year)}.png"
                if generate_wordcloud(freq, path, title=f"{int(year)} - Word Cloud"):
                    created.append(path)

    if aspects_df is not None and not aspects_df.empty and "matched_clause" in aspects_df.columns:
        for aspect, group in aspects_df.groupby("aspect"):
            tokens = group["matched_clause"].fillna("").astype(str).apply(str.split)
            freq = freq_dict_from_ngram_table(top_ngrams_by_count(tokens, (1, 1), top_n=60))
            path = wc_dir / "aspects" / f"{_slug(aspect)}.png"
            if generate_wordcloud(freq, path, title=f"{aspect.replace('_', ' ').title()} - Word Cloud"):
                created.append(path)

    logger.info("تولید ابر کلمات پایان یافت: %d فایل ساخته شد.", len(created))
    print(f"{len(created)} ابر کلمه در {wc_dir} ذخیره شد.")
    return created


def step_trends(args, aspects_df: pd.DataFrame | None = None) -> dict:
    df = _load_interim("05_sentiment")
    if df is None:
        df = step_sentiment(args)
    if df.empty:
        return {}

    if aspects_df is None:
        _, aspects_df = step_aspects(args, df=df)

    rating_trend_df = (
        build_rating_trend_table(df, "composite_score_weighted", group_column="airline_name")
        if "composite_score_weighted" in df.columns else pd.DataFrame()
    )
    sentiment_trend_df = build_sentiment_trend_table(df, group_column="airline_name")
    market_sentiment_trend_df = build_sentiment_trend_table(df)
    aspect_trend_df = build_aspect_trend_table(aspects_df) if aspects_df is not None and not aspects_df.empty else pd.DataFrame()
    trend_tests_df = (
        build_trend_tests_by_group(rating_trend_df, "avg_rating", group_column="airline_name")
        if not rating_trend_df.empty else pd.DataFrame()
    )
    emerging_df = detect_emerging_declining_aspects(aspect_trend_df) if not aspect_trend_df.empty else pd.DataFrame()

    return {
        "rating_trend_df": rating_trend_df,
        "sentiment_trend_df": sentiment_trend_df,
        "market_sentiment_trend_df": market_sentiment_trend_df,
        "aspect_trend_df": aspect_trend_df,
        "trend_tests_df": trend_tests_df,
        "emerging_df": emerging_df,
    }


def step_competitors(args, df: pd.DataFrame | None = None, aspects_df: pd.DataFrame | None = None,
                      trend_tests_df: pd.DataFrame | None = None) -> dict:
    if df is None:
        df = _load_interim("05_sentiment") or step_sentiment(args)
    if df.empty:
        return {}
    if aspects_df is None:
        _, aspects_df = step_aspects(args, df=df)
    if trend_tests_df is None:
        trend_tests_df = step_trends(args, aspects_df).get("trend_tests_df", pd.DataFrame())

    ranking_df = build_airline_ranking(df) if "composite_score_weighted" in df.columns else pd.DataFrame()
    per_metric_rankings_df = build_per_metric_rankings(df)
    consistency_df = (
        compute_service_consistency_score(df, "composite_score_weighted")
        if "composite_score_weighted" in df.columns else pd.DataFrame()
    )
    gaps_df = compute_competitive_gaps(ranking_df, "bayesian_score") if not ranking_df.empty else pd.DataFrame()
    performance_trend_matrix_df = (
        build_performance_trend_matrix(ranking_df, trend_tests_df)
        if not ranking_df.empty and not trend_tests_df.empty else pd.DataFrame()
    )

    aspect_summary_df = pd.DataFrame()
    importance_performance_df = pd.DataFrame()
    if aspects_df is not None and not aspects_df.empty:
        aspect_summary_df = aspects_df.groupby(["airline_name", "aspect"]).agg(
            net_score=("aspect_sentiment_score", "mean"),
            mention_count=("aspect", "size"),
        ).reset_index()

        market_aspect_summary = aspects_df.groupby("aspect").agg(
            net_score=("aspect_sentiment_score", "mean"),
            mention_count=("aspect", "size"),
        ).reset_index()
        market_aspect_summary["mention_share"] = (market_aspect_summary["mention_count"] / market_aspect_summary["mention_count"].sum()).round(3)
        importance_performance_df = build_importance_performance_matrix(market_aspect_summary)

    swot_by_airline = {}
    if not aspect_summary_df.empty and "airline_name" in df.columns:
        for airline in df["airline_name"].dropna().unique():
            swot_by_airline[airline] = build_airline_swot(airline, aspect_summary_df, gaps_df, trend_tests_df, consistency_df)

    opportunities_df = (
        build_iranian_airline_opportunities(args.iranian_airline, aspect_summary_df)
        if args.iranian_airline and not aspect_summary_df.empty else pd.DataFrame()
    )

    return {
        "ranking_df": ranking_df,
        "per_metric_rankings_df": per_metric_rankings_df,
        "consistency_df": consistency_df,
        "gaps_df": gaps_df,
        "performance_trend_matrix_df": performance_trend_matrix_df,
        "aspect_summary_df": aspect_summary_df,
        "importance_performance_df": importance_performance_df,
        "swot_by_airline": swot_by_airline,
        "opportunities_df": opportunities_df,
    }


def _build_analysis_bundle(args, df: pd.DataFrame, aspects_df: pd.DataFrame) -> dict:
    """تمام دیتافریم‌های تحلیلی مشترک بین export/report/visualize/all را یک‌بار می‌سازد."""
    topics_result = step_topics(args, df=df)
    trends_result = step_trends(args, aspects_df)
    competitors_result = step_competitors(args, df, aspects_df, trends_result.get("trend_tests_df"))
    descriptive_report = build_descriptive_report(df)

    # تحلیل محرک فقط روی یک متغیر هدفِ واقعاً مستقل (overall_rating یا recommended)
    # اجرا می‌شود، نه composite_score_weighted -- چون آن خودش میانگین وزنیِ
    # همین ستون‌های امتیازی است و استفاده از آن‌ها به‌عنوان ویژگی، نتیجه را
    # به‌طور تناقض‌آمیزی بدیهی می‌کند (آن‌ها که خودِ فرمول‌اند، مهم‌ترین می‌شوند).
    driver_result: dict = {}
    driver_target: str | None = None
    driver_features_base = [c for c in RATING_COLUMNS if c in df.columns]
    driver_features_base += [c for c in ("sentiment_score", "type_of_traveller", "seat_type", "airline_name") if c in df.columns]

    if "overall_rating" in df.columns:
        driver_target = "overall_rating"
        driver_features = [c for c in driver_features_base if c != "overall_rating"]
        driver_result = run_regression_drivers(df, "overall_rating", driver_features)
    elif "recommended" in df.columns:
        driver_target = "recommended"
        driver_features = [c for c in driver_features_base if c != "recommended"]
        driver_result = run_classification_drivers(df, "recommended", driver_features)
    else:
        logger.warning("ستون overall_rating یا recommended پیدا نشد؛ تحلیل محرک رضایت رد شد.")

    statistical_tests = []
    for group_column in ("type_of_traveller", "seat_type"):
        if group_column in df.columns and "composite_score_weighted" in df.columns:
            test_result = compare_groups(df, "composite_score_weighted", group_column)
            statistical_tests.append({
                "grouping": group_column, "test": test_result.get("test"),
                "p_value": test_result.get("p_value"), "significant": test_result.get("significant"),
                "eta_squared": test_result.get("eta_squared"),
            })
    statistical_tests_df = pd.DataFrame(statistical_tests)

    correlation_columns = [c for c in RATING_COLUMNS if c in df.columns]
    if "composite_score_weighted" in df.columns:
        correlation_columns.append("composite_score_weighted")
    correlation_df = correlation_matrix(df, correlation_columns) if len(correlation_columns) >= 2 else pd.DataFrame()

    mismatches_df = extract_sentiment_mismatches(df)
    aspect_keyword_report = build_aspect_keyword_report(aspects_df) if not aspects_df.empty else pd.DataFrame()

    return {
        "topics_result": topics_result,
        "trends_result": trends_result,
        "competitors_result": competitors_result,
        "descriptive_report": descriptive_report,
        "driver_result": driver_result,
        "driver_target": driver_target,
        "statistical_tests_df": statistical_tests_df,
        "correlation_df": correlation_df,
        "mismatches_df": mismatches_df,
        "aspect_keyword_report": aspect_keyword_report,
    }


def _write_excel_export(args, df: pd.DataFrame, bundle: dict, output_dir: Path) -> Path:
    competitors_result = bundle["competitors_result"]
    trends_result = bundle["trends_result"]
    descriptive_report = bundle["descriptive_report"]
    topics_result = bundle["topics_result"]
    driver_result = bundle["driver_result"]
    mismatches_df = bundle["mismatches_df"]

    aspect_summary_df = competitors_result.get("aspect_summary_df", pd.DataFrame())
    sheets = {
        "Executive_Summary": pd.DataFrame({
            "metric": ["Total Reviews", "Airlines", "Iranian Airline"],
            "value": [len(df), df["airline_name"].nunique() if "airline_name" in df.columns else 0, args.iranian_airline or "-"],
        }),
        "Airline_Ranking": competitors_result.get("ranking_df", pd.DataFrame()),
        "Rating_Summary": descriptive_report.get("by_airline", pd.DataFrame()),
        "Composite_Scores": descriptive_report.get("market", pd.DataFrame()),
        "Market_Benchmark": competitors_result.get("per_metric_rankings_df", pd.DataFrame()),
        "Competitive_Gaps": competitors_result.get("gaps_df", pd.DataFrame()),
        "Sentiment_Summary": trends_result.get("sentiment_trend_df", pd.DataFrame()),
        "Aspect_Summary": aspect_summary_df,
        "Strengths": aspect_summary_df.query("net_score >= 0.15") if not aspect_summary_df.empty else pd.DataFrame(),
        "Weaknesses": aspect_summary_df.query("net_score <= -0.15") if not aspect_summary_df.empty else pd.DataFrame(),
        "Traveller_Analysis": descriptive_report.get("by_traveller_type", pd.DataFrame()),
        "Seat_Type_Analysis": descriptive_report.get("by_seat_type", pd.DataFrame()),
        "Monthly_Trends": trends_result.get("rating_trend_df", pd.DataFrame()),
        "Quarterly_Trends": descriptive_report.get("by_quarter", pd.DataFrame()),
        "Yearly_Trends": descriptive_report.get("by_year", pd.DataFrame()),
        "Recent_Performance": trends_result.get("trend_tests_df", pd.DataFrame()),
        "Topic_Summary": topics_result.get("topics_df", pd.DataFrame()),
        "Keywords_Positive": topics_result.get("keyword_report", {}).get("keywords_positive", pd.DataFrame()),
        "Keywords_Negative": topics_result.get("keyword_report", {}).get("keywords_negative", pd.DataFrame()),
        "Emerging_Issues": trends_result.get("emerging_df", pd.DataFrame()),
        "Statistical_Tests": bundle["statistical_tests_df"],
        "Model_Importance": driver_result.get("feature_importance", pd.DataFrame()),
        "Service_Consistency": competitors_result.get("consistency_df", pd.DataFrame()),
        "SWOT": flatten_swot_for_excel(competitors_result.get("swot_by_airline", {})),
        "Iranian_Airline_Opportunities": competitors_result.get("opportunities_df", pd.DataFrame()),
        "Data_Quality": pd.DataFrame({
            "metric": ["Total Reviews", "Sentiment-Rating Mismatches"],
            "value": [len(df), len(mismatches_df)],
        }),
    }
    path = export_full_report(sheets, output_dir / "airline_competitor_analysis.xlsx")

    if not mismatches_df.empty:
        mismatches_df.to_excel(output_dir / "sentiment_rating_mismatches.xlsx", index=False)

    return path


def _write_html_report(args, df: pd.DataFrame, bundle: dict, output_dir: Path) -> Path:
    competitors_result = bundle["competitors_result"]
    trends_result = bundle["trends_result"]
    reports_dir = output_dir / "reports"
    return generate_html_report(
        reports_dir / "executive_report.html",
        ranking_df=competitors_result.get("ranking_df"),
        swot_by_airline=competitors_result.get("swot_by_airline"),
        trend_df=trends_result.get("trend_tests_df"),
        emerging_df=trends_result.get("emerging_df"),
        driver_importance_df=bundle["driver_result"].get("feature_importance"),
        gaps_df=competitors_result.get("gaps_df"),
        opportunities_df=competitors_result.get("opportunities_df"),
        n_reviews=len(df),
        n_airlines=df["airline_name"].nunique() if "airline_name" in df.columns else 0,
        iranian_airline=args.iranian_airline,
    )


def _write_all_charts(df: pd.DataFrame, aspects_df: pd.DataFrame, bundle: dict, output_dir: Path) -> list[Path]:
    competitors_result = bundle["competitors_result"]
    trends_result = bundle["trends_result"]
    figures_dir = output_dir / "figures"

    created: list[Path] = []
    created += export_data_quality_charts(df, figures_dir)
    created += export_rating_charts(df, bundle["descriptive_report"], figures_dir)
    created += export_ranking_charts(
        competitors_result.get("ranking_df", pd.DataFrame()),
        competitors_result.get("per_metric_rankings_df", pd.DataFrame()),
        competitors_result.get("consistency_df", pd.DataFrame()),
        figures_dir,
    )
    created += export_sentiment_charts(df, figures_dir)
    created += export_aspect_charts(aspects_df, competitors_result.get("aspect_summary_df", pd.DataFrame()), figures_dir)
    created += export_strengths_weaknesses_charts(competitors_result.get("aspect_summary_df", pd.DataFrame()), figures_dir)
    created += export_traveller_type_charts(df, aspects_df, figures_dir)
    created += export_seat_type_charts(df, aspects_df, figures_dir)
    created += export_time_trend_charts(
        trends_result.get("rating_trend_df", pd.DataFrame()),
        trends_result.get("sentiment_trend_df", pd.DataFrame()),
        trends_result.get("aspect_trend_df", pd.DataFrame()),
        figures_dir,
    )
    created += export_market_sentiment_trend_chart(trends_result.get("market_sentiment_trend_df", pd.DataFrame()), figures_dir)
    created += export_topic_modeling_charts(
        bundle["topics_result"].get("topics_df", pd.DataFrame()),
        bundle["topics_result"].get("topic_assignments_df", pd.DataFrame()),
        df["sentiment_label"] if "sentiment_label" in df.columns else None,
        figures_dir,
    )
    created += export_statistical_charts(
        bundle["correlation_df"], bundle["driver_result"].get("feature_importance", pd.DataFrame()),
        bundle["driver_target"], bundle["statistical_tests_df"], figures_dir,
    )
    created += export_competitive_charts(
        competitors_result.get("gaps_df", pd.DataFrame()),
        competitors_result.get("consistency_df", pd.DataFrame()),
        competitors_result.get("performance_trend_matrix_df", pd.DataFrame()),
        competitors_result.get("importance_performance_df", pd.DataFrame()),
        competitors_result.get("per_metric_rankings_df", pd.DataFrame()),
        competitors_result.get("opportunities_df", pd.DataFrame()),
        figures_dir,
    )
    created += export_swot_charts(competitors_result.get("swot_by_airline", {}), figures_dir)
    created += build_executive_summary_folder(figures_dir)

    created = [c for c in created if c is not None]
    logger.info("تولید نمودارها پایان یافت: %d فایل ساخته شد.", len(created))
    return created


def step_export(args) -> Path | None:
    df = _load_full_dataset(args)
    if df.empty:
        print("هیچ داده‌ای برای خروجی اکسل پیدا نشد.")
        return None
    aspects_df = _load_full_aspects(args, df)
    bundle = _build_analysis_bundle(args, df, aspects_df)
    output_dir = Path(args.output_dir) if args.output_dir else get_output_folder()
    output_dir.mkdir(parents=True, exist_ok=True)
    path = _write_excel_export(args, df, bundle, output_dir)
    print(f"گزارش اکسل ذخیره شد: {path}")
    return path


def step_report(args) -> Path | None:
    df = _load_full_dataset(args)
    if df.empty:
        print("هیچ داده‌ای برای گزارش مدیریتی پیدا نشد.")
        return None
    aspects_df = _load_full_aspects(args, df)
    bundle = _build_analysis_bundle(args, df, aspects_df)
    output_dir = Path(args.output_dir) if args.output_dir else get_output_folder()
    output_dir.mkdir(parents=True, exist_ok=True)
    path = _write_html_report(args, df, bundle, output_dir)
    print(f"گزارش مدیریتی HTML ذخیره شد: {path}")
    return path


def step_visualize(args) -> list[Path]:
    df = _load_full_dataset(args)
    if df.empty:
        print("هیچ داده‌ای برای نمودارسازی پیدا نشد.")
        return []
    aspects_df = _load_full_aspects(args, df)
    bundle = _build_analysis_bundle(args, df, aspects_df)
    output_dir = Path(args.output_dir) if args.output_dir else get_output_folder()
    output_dir.mkdir(parents=True, exist_ok=True)
    created = _write_all_charts(df, aspects_df, bundle, output_dir)
    print(f"{len(created)} نمودار در {output_dir / 'figures'} ذخیره شد.")
    return created


def run_all(args) -> None:
    output_dir = Path(args.output_dir) if args.output_dir else get_output_folder()
    output_dir.mkdir(parents=True, exist_ok=True)

    df = step_sentiment(args)
    if df.empty:
        print("هیچ داده‌ای برای پردازش پیدا نشد؛ config/settings.yaml (paths.input_folder) را بررسی کنید.")
        return

    _, aspects_df = step_aspects(args, df=df)
    bundle = _build_analysis_bundle(args, df, aspects_df)

    # --- ذخیره‌ی داده‌های پردازش‌شده (طبق مشخصات پروژه) ---
    _PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    df.to_parquet(_PROCESSED_DIR / "cleaned_reviews.parquet", index=False)
    df.to_csv(_PROCESSED_DIR / "cleaned_reviews.csv", index=False)
    rating_trend_df = bundle["trends_result"].get("rating_trend_df", pd.DataFrame())
    if not rating_trend_df.empty:
        rating_trend_df.to_parquet(_PROCESSED_DIR / "monthly_airline_metrics.parquet", index=False)

    excel_path = _write_excel_export(args, df, bundle, output_dir)
    report_path = _write_html_report(args, df, bundle, output_dir)
    wordcloud_paths = step_wordclouds(args)
    chart_paths = _write_all_charts(df, aspects_df, bundle, output_dir)

    logger.info("پایپ‌لاین کامل با موفقیت اجرا شد. خروجی‌ها در: %s", output_dir)
    print(f"\nپایپ‌لاین با موفقیت اجرا شد. {len(df)} نظر از {df['airline_name'].nunique() if 'airline_name' in df.columns else 0} ایرلاین پردازش شد.")
    print(f"اکسل: {excel_path}")
    print(f"گزارش مدیریتی: {report_path}")
    print(f"{len(wordcloud_paths)} ابر کلمه و {len(chart_paths)} نمودار ساخته شد.")
    print(f"خروجی‌ها: {output_dir}")


def main() -> None:
    args = parse_args()

    step_functions = {
        "inspect": lambda: print("برای بازرسی اولیه از inspect_dataset.py استفاده کنید: python inspect_dataset.py"),
        "validate": lambda: step_validate(args),
        "clean": lambda: step_clean(args),
        "ratings": lambda: step_ratings(args),
        "sentiment": lambda: step_sentiment(args),
        "aspects": lambda: step_aspects(args),
        "topics": lambda: step_topics(args),
        "trends": lambda: step_trends(args),
        "competitors": lambda: step_competitors(args),
        "wordclouds": lambda: step_wordclouds(args),
        "visualize": lambda: step_visualize(args),
        "export": lambda: step_export(args),
        "report": lambda: step_report(args),
        "all": lambda: run_all(args),
    }

    step_functions[args.step]()


if __name__ == "__main__":
    main()
