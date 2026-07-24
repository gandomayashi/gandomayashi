"""Main pipeline entry point for the multi-airline competitor analysis.

Usage:
    python main.py --step all
    python main.py --step all --iranian-airline "Iran Air"
    python main.py --step inspect
    python main.py --sample-size 1000
    python main.py --airlines "Emirates,Qatar Airways"
    python main.py --start-date 2022-01-01 --end-date 2026-12-31

هر --step پیش‌نیازهای خودش را (اگر نتیجه‌ی میانی ذخیره‌شده‌ای در data/interim
نباشد) از ابتدا اجرا می‌کند، تا اجرای مرحله‌ای همیشه امکان‌پذیر باشد.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.aspect_matcher import AspectMatcher
from src.aspect_sentiment import analyze_aspects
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
from src.keyword_analysis import build_aspect_keyword_report, build_keyword_report
from src.language_detection import add_language_columns
from src.rating_analysis import add_composite_scores, build_airline_ranking, build_per_metric_rankings
from src.report_generator import generate_html_report
from src.sentiment_analysis import analyze_sentiment, extract_sentiment_mismatches, validate_sentiment_against_rating
from src.statistical_analysis import compare_groups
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
from src.visualization import freq_dict_from_ngram_table, generate_wordcloud, plot_bar_chart

logger = setup_logging()

STEPS = ["inspect", "validate", "clean", "ratings", "sentiment", "aspects", "topics", "trends", "competitors", "export", "all"]
STEP_ORDER = STEPS[:-1]  # بدون "all"

_INTERIM_DIR = PROJECT_ROOT / "data" / "interim"
_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"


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
    return parser.parse_args()


def _save_interim(df: pd.DataFrame, name: str) -> None:
    _INTERIM_DIR.mkdir(parents=True, exist_ok=True)
    df.to_parquet(_INTERIM_DIR / f"{name}.parquet", index=False)


def _load_interim(name: str) -> pd.DataFrame | None:
    path = _INTERIM_DIR / f"{name}.parquet"
    return pd.read_parquet(path) if path.exists() else None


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


def step_aspects(args) -> tuple[pd.DataFrame, pd.DataFrame]:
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


def step_topics(args) -> dict:
    df = _load_interim("05_sentiment")
    if df is None:
        df = step_sentiment(args)
    if df.empty:
        return {}

    keyword_report = build_keyword_report(df)
    topics_df, topic_assignments_df = build_topic_model(df)

    output_dir = Path(args.output_dir) if args.output_dir else get_output_folder()
    wordclouds_dir = output_dir / "wordclouds"
    if "sentiment_label" in df.columns:
        positive_tokens = df.loc[df["sentiment_label"] == "positive", "comment_tokens"] if "comment_tokens" in df.columns else None
        negative_tokens = df.loc[df["sentiment_label"] == "negative", "comment_tokens"] if "comment_tokens" in df.columns else None
        if positive_tokens is not None:
            from src.keyword_analysis import top_ngrams_by_count
            pos_freq = freq_dict_from_ngram_table(top_ngrams_by_count(positive_tokens, (1, 2), top_n=100))
            generate_wordcloud(pos_freq, wordclouds_dir / "market_positive.png", title="Positive Reviews - Word Cloud")
        if negative_tokens is not None:
            from src.keyword_analysis import top_ngrams_by_count
            neg_freq = freq_dict_from_ngram_table(top_ngrams_by_count(negative_tokens, (1, 2), top_n=100))
            generate_wordcloud(neg_freq, wordclouds_dir / "market_negative.png", title="Negative Reviews - Word Cloud")

    return {"keyword_report": keyword_report, "topics_df": topics_df, "topic_assignments_df": topic_assignments_df}


def step_trends(args, aspects_df: pd.DataFrame | None = None) -> dict:
    df = _load_interim("05_sentiment")
    if df is None:
        df = step_sentiment(args)
    if df.empty:
        return {}

    if aspects_df is None:
        _, aspects_df = step_aspects(args)

    rating_trend_df = (
        build_rating_trend_table(df, "composite_score_weighted", group_column="airline_name")
        if "composite_score_weighted" in df.columns else pd.DataFrame()
    )
    sentiment_trend_df = build_sentiment_trend_table(df, group_column="airline_name")
    aspect_trend_df = build_aspect_trend_table(aspects_df) if aspects_df is not None and not aspects_df.empty else pd.DataFrame()
    trend_tests_df = (
        build_trend_tests_by_group(rating_trend_df, "avg_rating", group_column="airline_name")
        if not rating_trend_df.empty else pd.DataFrame()
    )
    emerging_df = detect_emerging_declining_aspects(aspect_trend_df) if not aspect_trend_df.empty else pd.DataFrame()

    return {
        "rating_trend_df": rating_trend_df,
        "sentiment_trend_df": sentiment_trend_df,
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
        _, aspects_df = step_aspects(args)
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


def run_all(args) -> None:
    output_dir = Path(args.output_dir) if args.output_dir else get_output_folder()
    output_dir.mkdir(parents=True, exist_ok=True)

    df = step_sentiment(args)
    if df.empty:
        print("هیچ داده‌ای برای پردازش پیدا نشد؛ config/settings.yaml (paths.input_folder) را بررسی کنید.")
        return

    _, aspects_df = step_aspects(args)
    topics_result = step_topics(args)
    trends_result = step_trends(args, aspects_df)
    competitors_result = step_competitors(args, df, aspects_df, trends_result.get("trend_tests_df"))

    descriptive_report = build_descriptive_report(df)

    # تحلیل محرک فقط روی یک متغیر هدفِ واقعاً مستقل (overall_rating یا recommended)
    # اجرا می‌شود، نه composite_score_weighted -- چون آن خودش میانگین وزنیِ
    # همین ستون‌های امتیازی است و استفاده از آن‌ها به‌عنوان ویژگی، نتیجه را
    # به‌طور تناقض‌آمیزی بدیهی می‌کند (آن‌ها که خودِ فرمول‌اند، مهم‌ترین می‌شوند).
    driver_result = {}
    driver_features_base = [c for c in RATING_COLUMNS if c in df.columns]
    driver_features_base += [c for c in ("sentiment_score", "type_of_traveller", "seat_type", "airline_name") if c in df.columns]

    if "overall_rating" in df.columns:
        driver_features = [c for c in driver_features_base if c != "overall_rating"]
        driver_result = run_regression_drivers(df, "overall_rating", driver_features)
    elif "recommended" in df.columns:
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

    mismatches_df = extract_sentiment_mismatches(df)
    aspect_keyword_report = build_aspect_keyword_report(aspects_df) if not aspects_df.empty else pd.DataFrame()

    # --- ذخیره‌ی داده‌های پردازش‌شده (طبق مشخصات پروژه) ---
    _PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    df.to_parquet(_PROCESSED_DIR / "cleaned_reviews.parquet", index=False)
    df.to_csv(_PROCESSED_DIR / "cleaned_reviews.csv", index=False)
    if not trends_result.get("rating_trend_df", pd.DataFrame()).empty:
        trends_result["rating_trend_df"].to_parquet(_PROCESSED_DIR / "monthly_airline_metrics.parquet", index=False)

    # --- شیت‌های اکسل ---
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
        "Aspect_Summary": competitors_result.get("aspect_summary_df", pd.DataFrame()),
        "Strengths": competitors_result.get("aspect_summary_df", pd.DataFrame()).query("net_score >= 0.15") if not competitors_result.get("aspect_summary_df", pd.DataFrame()).empty else pd.DataFrame(),
        "Weaknesses": competitors_result.get("aspect_summary_df", pd.DataFrame()).query("net_score <= -0.15") if not competitors_result.get("aspect_summary_df", pd.DataFrame()).empty else pd.DataFrame(),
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
        "Statistical_Tests": statistical_tests_df,
        "Model_Importance": driver_result.get("feature_importance", pd.DataFrame()),
        "Service_Consistency": competitors_result.get("consistency_df", pd.DataFrame()),
        "SWOT": flatten_swot_for_excel(competitors_result.get("swot_by_airline", {})),
        "Iranian_Airline_Opportunities": competitors_result.get("opportunities_df", pd.DataFrame()),
        "Data_Quality": pd.DataFrame({
            "metric": ["Total Reviews", "Sentiment-Rating Mismatches"],
            "value": [len(df), len(mismatches_df)],
        }),
    }
    export_full_report(sheets, output_dir / "airline_competitor_analysis.xlsx")

    if not mismatches_df.empty:
        mismatches_df.to_excel(output_dir / "sentiment_rating_mismatches.xlsx", index=False)

    # --- گزارش HTML ---
    reports_dir = output_dir / "reports"
    generate_html_report(
        reports_dir / "executive_report.html",
        ranking_df=competitors_result.get("ranking_df"),
        swot_by_airline=competitors_result.get("swot_by_airline"),
        trend_df=trends_result.get("trend_tests_df"),
        emerging_df=trends_result.get("emerging_df"),
        driver_importance_df=driver_result.get("feature_importance"),
        gaps_df=competitors_result.get("gaps_df"),
        opportunities_df=competitors_result.get("opportunities_df"),
        n_reviews=len(df),
        n_airlines=df["airline_name"].nunique() if "airline_name" in df.columns else 0,
        iranian_airline=args.iranian_airline,
    )

    # --- نمودار رتبه‌بندی ---
    ranking_df = competitors_result.get("ranking_df", pd.DataFrame())
    if not ranking_df.empty:
        plot_bar_chart(
            ranking_df["airline_name"].tolist(), ranking_df["bayesian_score"].tolist(),
            title="Airline Ranking (Bayesian Score)", output_path=output_dir / "figures" / "airline_ranking.png",
            xlabel="Bayesian Score",
        )

    logger.info("پایپ‌لاین کامل با موفقیت اجرا شد. خروجی‌ها در: %s", output_dir)
    print(f"\nپایپ‌لاین با موفقیت اجرا شد. {len(df)} نظر از {df['airline_name'].nunique() if 'airline_name' in df.columns else 0} ایرلاین پردازش شد.")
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
        "export": lambda: run_all(args),
        "all": lambda: run_all(args),
    }

    step_functions[args.step]()


if __name__ == "__main__":
    main()
