"""Main CLI orchestrator for the airline review analysis pipeline.

Examples
--------
python main.py --step all
python main.py --step inspect
python main.py --step all --airlines "Air Arabia,Emirates"
python main.py --step all --start-date 2020-01-01 --end-date 2026-12-31
python main.py --step visualize --use-cached-data
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from inspect_dataset import inspect_folder
from src.aspect_sentiment import aspect_summary_by_group, build_aspect_level_reviews
from src.config import RATING_COLUMNS, Settings, load_settings
from src.data_cleaner import clean_dataset
from src.data_loader import load_all_airline_files
from src.data_validator import column_type_summary, standardize_columns
from src.excel_exporter import (
    export_aspect_level_workbook,
    export_main_workbook,
    export_processed_data,
    export_sentiment_rating_comparison_workbook,
)
from src.keyword_analysis import (
    build_sentiment_term_tables,
    build_top_words_bigrams_trigrams,
    tfidf_distinguishing_terms,
)
from src.rating_analysis import (
    add_service_average_score,
    build_sentiment_rating_comparison,
    comparison_correlation_summary,
    extract_inconsistent_examples,
    rank_airlines_by_service,
    rating_statistics,
)
from src.sentiment_analysis import add_sentiment_columns
from src.text_preprocessor import add_preprocessing_columns
from src.time_analysis import add_time_columns, run_time_analysis
from src.traveller_analysis import run_traveller_analysis, traveller_type_by_airline_heatmap_data
from src.utils import as_token_list, ensure_dir, get_logger, log_step_duration, setup_logging
from src.visualization import generate_airline_charts, generate_market_comparison_charts
from src.wordcloud_generator import generate_all_wordclouds

STEPS = [
    "all",
    "inspect",
    "clean",
    "text",
    "sentiment",
    "aspects",
    "ratings",
    "travellers",
    "trends",
    "wordclouds",
    "visualize",
    "export",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Airline review text/sentiment analysis pipeline.")
    parser.add_argument("--step", choices=STEPS, default="all", help="Which pipeline stage to run.")
    parser.add_argument("--airlines", type=str, default=None, help="Comma-separated airline names to restrict analysis to.")
    parser.add_argument("--start-date", type=str, default=None, help="Only include reviews with date_flown >= this date (YYYY-MM-DD).")
    parser.add_argument("--end-date", type=str, default=None, help="Only include reviews with date_flown <= this date (YYYY-MM-DD).")
    parser.add_argument("--use-cached-data", action="store_true", help="Reuse outputs/processed_data instead of rebuilding from raw files.")
    return parser.parse_args()


def _apply_filters(df: pd.DataFrame, airlines: list[str] | None, start_date, end_date) -> pd.DataFrame:
    if airlines:
        df = df[df["airline_name"].isin(airlines)]
    if start_date is not None and "date_flown" in df.columns:
        df = df[df["date_flown"] >= start_date]
    if end_date is not None and "date_flown" in df.columns:
        df = df[df["date_flown"] <= end_date]
    return df.reset_index(drop=True)


def build_base_dataset(settings: Settings) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load, clean, preprocess, score sentiment and extract aspects.
    Returns (cleaned_df, aspect_df, removed_log)."""
    logger = get_logger()

    with log_step_duration("load_all_airline_files"):
        load_result = load_all_airline_files(settings.input_folder)
    if load_result.errors:
        logger.warning("File load errors: %s", load_result.errors)

    with log_step_duration("standardize_columns"):
        df = standardize_columns(load_result.data)

    with log_step_duration("clean_dataset"):
        cleaning = clean_dataset(df, settings)
        df = cleaning.data

    with log_step_duration("add_preprocessing_columns"):
        df = add_preprocessing_columns(df)

    with log_step_duration("add_sentiment_columns"):
        df = add_sentiment_columns(df, settings)

    with log_step_duration("add_service_average_score"):
        df = add_service_average_score(df, settings.rating_columns)

    with log_step_duration("add_time_columns"):
        df = add_time_columns(df, settings)

    with log_step_duration("build_aspect_level_reviews"):
        aspect_df = build_aspect_level_reviews(df, settings)

    return df, aspect_df, cleaning.removed_log


def load_cached_dataset(settings: Settings) -> tuple[pd.DataFrame, pd.DataFrame] | None:
    processed_dir = settings.output_folder / "processed_data"
    cleaned_path = processed_dir / "cleaned_reviews.parquet"
    aspect_path = processed_dir / "aspect_level_reviews.parquet"
    if not cleaned_path.exists():
        return None
    df = pd.read_parquet(cleaned_path)
    aspect_df = pd.read_parquet(aspect_path) if aspect_path.exists() else pd.DataFrame()
    return df, aspect_df


def build_data_quality_sheet(df: pd.DataFrame, removed_log: pd.DataFrame) -> pd.DataFrame:
    col_summary = column_type_summary(df)
    quality_counts = (
        df.groupby("airline_name")["data_quality_flag"].value_counts().unstack(fill_value=0)
        if "data_quality_flag" in df.columns
        else pd.DataFrame()
    )
    removed_summary = (
        removed_log["reason"].value_counts().rename_axis("reason").reset_index(name="count")
        if not removed_log.empty
        else pd.DataFrame(columns=["reason", "count"])
    )
    return pd.concat(
        [
            pd.DataFrame({"section": ["column_summary"]}),
            col_summary,
            pd.DataFrame({"section": ["quality_flag_counts_by_airline"]}),
            quality_counts.reset_index() if not quality_counts.empty else pd.DataFrame(),
            pd.DataFrame({"section": ["removed_rows_summary"]}),
            removed_summary,
        ],
        ignore_index=True,
        sort=False,
    )


def build_airline_overview(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for airline, sub in list(df.groupby("airline_name")) + [("Market (All Airlines)", df)]:
        word_counts = sub["comment_clean"].fillna("").str.split().apply(len)
        all_words = [w for lemmas in sub.get("comment_filtered_lemmas", []) for w in as_token_list(lemmas)]
        rows.append(
            {
                "airline_name": airline,
                "n_reviews": len(sub),
                "n_valid_reviews": int(sub["is_valid_comment"].sum()) if "is_valid_comment" in sub else None,
                "avg_comment_length_words": round(word_counts.mean(), 2) if len(sub) else 0,
                "median_comment_length_words": word_counts.median() if len(sub) else 0,
                "min_comment_length_words": int(word_counts.min()) if len(sub) else 0,
                "max_comment_length_words": int(word_counts.max()) if len(sub) else 0,
                "total_words": len(all_words),
                "unique_words": len(set(all_words)),
                "dominant_sentiment": sub["sentiment_label"].mode().iloc[0] if "sentiment_label" in sub and not sub.empty else None,
            }
        )
    return pd.DataFrame(rows)


def build_sentiment_summary(df: pd.DataFrame) -> pd.DataFrame:
    if "sentiment_label" not in df.columns:
        return pd.DataFrame()
    rows = []
    for airline, sub in list(df.groupby("airline_name")) + [("Market (All Airlines)", df)]:
        n = len(sub)
        n_pos = int((sub["sentiment_label"] == "positive").sum())
        n_neg = int((sub["sentiment_label"] == "negative").sum())
        n_neu = int((sub["sentiment_label"] == "neutral").sum())
        rows.append(
            {
                "airline_name": airline,
                "n_positive": n_pos,
                "n_negative": n_neg,
                "n_neutral": n_neu,
                "pct_positive": round(100 * n_pos / n, 2) if n else 0.0,
                "pct_negative": round(100 * n_neg / n, 2) if n else 0.0,
                "pct_neutral": round(100 * n_neu / n, 2) if n else 0.0,
                "avg_sentiment_score": round(sub["sentiment_score"].mean(), 4) if n else 0.0,
                "median_sentiment_score": round(sub["sentiment_score"].median(), 4) if n else 0.0,
                "dominant_sentiment": sub["sentiment_label"].mode().iloc[0] if n else None,
            }
        )
    return pd.DataFrame(rows)


def extract_top_sentiment_comments(df: pd.DataFrame, label: str, top_n: int = 5) -> pd.DataFrame:
    if "sentiment_label" not in df.columns:
        return pd.DataFrame()
    rows = []
    for airline, sub in list(df.groupby("airline_name")) + [("Market (All Airlines)", df)]:
        subset = sub[sub["sentiment_label"] == label]
        if label == "positive":
            top = subset.nlargest(top_n, "sentiment_score")
        elif label == "negative":
            top = subset.nsmallest(top_n, "sentiment_score")
        else:
            top = subset.reindex(subset["sentiment_score"].abs().sort_values().index).head(top_n)
        for _, r in top.iterrows():
            rows.append(
                {
                    "airline_name": airline,
                    "review_id": r.get("review_id"),
                    "sentiment_score": r.get("sentiment_score"),
                    "comment": r.get("comment_original"),
                }
            )
    return pd.DataFrame(rows)


def run_pipeline(args: argparse.Namespace) -> None:
    settings = load_settings()
    setup_logging(settings.log_folder, settings.log_level)
    logger = get_logger()

    if args.step == "inspect":
        with log_step_duration("inspect"):
            inspect_folder(settings.input_folder, settings.output_folder / "data_inspection_report.xlsx")
        return

    airlines_filter = [a.strip() for a in args.airlines.split(",")] if args.airlines else None
    start_date = pd.Timestamp(args.start_date) if args.start_date else None
    end_date = pd.Timestamp(args.end_date) if args.end_date else None

    cached = load_cached_dataset(settings) if args.use_cached_data else None
    if cached is not None:
        logger.info("Using cached processed data from outputs/processed_data")
        df, aspect_df = cached
        removed_log = pd.DataFrame()
    else:
        df, aspect_df, removed_log = build_base_dataset(settings)

    df = _apply_filters(df, airlines_filter, start_date, end_date)
    if not aspect_df.empty:
        aspect_df = aspect_df[aspect_df["review_id"].isin(df["review_id"])].reset_index(drop=True)

    if df.empty:
        logger.error("No data available after loading/filtering; aborting.")
        return

    processed_dir = settings.output_folder / "processed_data"
    if args.step in ("all", "clean", "text", "sentiment", "aspects", "export") and cached is None:
        export_processed_data(df, aspect_df, pd.DataFrame(), processed_dir)

    if args.step == "aspects":
        export_aspect_level_workbook(aspect_df, settings.output_folder / "aspect_level_reviews.xlsx")
        return
    if args.step in ("clean", "text", "sentiment"):
        logger.info("Step '%s' complete; processed data written to %s", args.step, processed_dir)
        return

    with log_step_duration("rating_analysis"):
        df = add_service_average_score(df, settings.rating_columns) if "service_average_score" not in df.columns else df
        rating_stats = rating_statistics(df, settings, "airline_name")
        ranking = rank_airlines_by_service(df, settings)
        comparison = build_sentiment_rating_comparison(df, aspect_df)
        correlation = comparison_correlation_summary(comparison)
        inconsistent_examples = extract_inconsistent_examples(comparison, df)

    if args.step == "ratings":
        write_ratings_only(rating_stats, ranking, comparison, correlation, settings)
        return

    with log_step_duration("traveller_analysis"):
        traveller_results = run_traveller_analysis(df, aspect_df, settings)

    if args.step == "travellers":
        write_travellers_only(traveller_results, settings)
        return

    with log_step_duration("time_analysis"):
        time_results = run_time_analysis(df, aspect_df, settings)

    if args.step == "trends":
        write_trends_only(time_results, settings)
        return

    with log_step_duration("keyword_analysis"):
        top_ngrams = build_top_words_bigrams_trigrams(df, settings)
        tfidf_terms = tfidf_distinguishing_terms(df, settings)
        sentiment_terms = build_sentiment_term_tables(df, settings)

    if args.step == "wordclouds":
        with log_step_duration("wordclouds"):
            generate_all_wordclouds(df, aspect_df, settings, settings.output_folder / "wordclouds")
        return

    if args.step == "visualize":
        run_visualizations(df, aspect_df, time_results, ranking, traveller_results, sentiment_terms, settings)
        return

    # step == "export" or "all": run everything and write final outputs.
    if args.step == "all":
        with log_step_duration("wordclouds"):
            generate_all_wordclouds(df, aspect_df, settings, settings.output_folder / "wordclouds")
        run_visualizations(df, aspect_df, time_results, ranking, traveller_results, sentiment_terms, settings)

    with log_step_duration("excel_export"):
        aspect_summary = aspect_summary_by_group(aspect_df, ["airline_name"]) if not aspect_df.empty else pd.DataFrame()
        sheets = {
            "Data_Quality": build_data_quality_sheet(df, removed_log),
            "Airline_Overview": build_airline_overview(df),
            "Sentiment_Summary": build_sentiment_summary(df),
            "Positive_Comments": extract_top_sentiment_comments(df, "positive"),
            "Negative_Comments": extract_top_sentiment_comments(df, "negative"),
            "Neutral_Comments": extract_top_sentiment_comments(df, "neutral"),
            "Aspect_Summary": aspect_summary,
            "Aspect_Positive": aspect_summary[aspect_summary.get("pct_positive", 0) > 0] if not aspect_summary.empty else pd.DataFrame(),
            "Aspect_Negative": aspect_summary[aspect_summary.get("pct_negative", 0) > 0] if not aspect_summary.empty else pd.DataFrame(),
            "Aspect_Neutral": aspect_summary[aspect_summary.get("pct_neutral", 0) > 0] if not aspect_summary.empty else pd.DataFrame(),
            "Rating_Summary": rating_stats,
            "Rating_Ranking": ranking,
            "Service_Average": ranking[["airline_name", "mean_service_average", "rank"]] if not ranking.empty else pd.DataFrame(),
            "Traveller_Type_Summary": traveller_results.get("traveller_summary_by_airline", pd.DataFrame()),
            "Traveller_Sentiment": traveller_results.get("traveller_summary_by_airline", pd.DataFrame()),
            "Traveller_Ratings": traveller_results.get("traveller_aspect_summary", pd.DataFrame()),
            "Monthly_Trends": time_results.get("monthly_trends", pd.DataFrame()),
            "Quarterly_Trends": time_results.get("quarterly_trends", pd.DataFrame()),
            "Yearly_Trends": time_results.get("yearly_trends", pd.DataFrame()),
            "Top_Words": top_ngrams.get("top_words", pd.DataFrame()),
            "Top_Bigrams": top_ngrams.get("top_bigrams", pd.DataFrame()),
            "Top_Trigrams": top_ngrams.get("top_trigrams", pd.DataFrame()),
            "Positive_Terms": sentiment_terms.get("positive", pd.DataFrame()),
            "Negative_Terms": sentiment_terms.get("negative", pd.DataFrame()),
            "Neutral_Terms": sentiment_terms.get("neutral", pd.DataFrame()),
            "Sentiment_Rating_Comparison": comparison,
        }
        export_main_workbook(sheets, settings.output_folder / "airline_text_analysis.xlsx")
        export_aspect_level_workbook(aspect_df, settings.output_folder / "aspect_level_reviews.xlsx")
        export_sentiment_rating_comparison_workbook(
            comparison, correlation, inconsistent_examples, settings.output_folder / "sentiment_rating_comparison.xlsx"
        )
        export_processed_data(df, aspect_df, time_results.get("monthly_trends", pd.DataFrame()), processed_dir)

    logger.info("Pipeline step '%s' complete.", args.step)


def write_ratings_only(rating_stats, ranking, comparison, correlation, settings: Settings) -> None:
    from src.excel_exporter import write_workbook

    write_workbook(
        {"Rating_Summary": rating_stats, "Rating_Ranking": ranking, "Sentiment_Rating_Comparison": comparison, "Correlation_Summary": correlation},
        settings.output_folder / "tables" / "rating_analysis.xlsx",
    )


def write_travellers_only(traveller_results: dict, settings: Settings) -> None:
    from src.excel_exporter import write_workbook

    write_workbook(
        {
            "Traveller_Summary": traveller_results.get("traveller_summary_by_airline", pd.DataFrame()),
            "Traveller_Aspect_Summary": traveller_results.get("traveller_aspect_summary", pd.DataFrame()),
            "Business_vs_Leisure": traveller_results.get("business_vs_leisure", pd.DataFrame()),
            "Solo_vs_Family": traveller_results.get("solo_vs_family", pd.DataFrame()),
        },
        settings.output_folder / "tables" / "traveller_analysis.xlsx",
    )


def write_trends_only(time_results: dict, settings: Settings) -> None:
    from src.excel_exporter import write_workbook

    write_workbook(time_results, settings.output_folder / "tables" / "time_analysis.xlsx")


def run_visualizations(df, aspect_df, time_results, ranking, traveller_results, sentiment_terms, settings: Settings) -> None:
    logger = get_logger()
    with log_step_duration("visualize_airlines"):
        monthly = time_results.get("monthly_trends", pd.DataFrame())
        for airline, sub in df.groupby("airline_name"):
            aspect_sub = aspect_df[aspect_df["airline_name"] == airline] if not aspect_df.empty else aspect_df
            generate_airline_charts(
                airline, sub, aspect_sub, monthly, sentiment_terms, settings, settings.output_folder / "figures" / "airlines"
            )
    with log_step_duration("visualize_market"):
        traveller_pivot = traveller_type_by_airline_heatmap_data(df, settings)
        generate_market_comparison_charts(
            df, aspect_df, ranking, traveller_pivot, settings, settings.output_folder / "figures" / "comparisons"
        )
    logger.info("Visualization complete.")


if __name__ == "__main__":
    ensure_dir(Path("logs"))
    run_pipeline(parse_args())
