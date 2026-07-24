"""Excel export: writes the main multi-sheet workbook plus the two
standalone workbooks (aspect_level_reviews.xlsx, sentiment_rating_comparison.xlsx)
described in the project spec. Any single sheet that fails to write is
logged and skipped rather than aborting the whole export.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.utils import ensure_dir, excel_sheet_name, get_logger

MAIN_WORKBOOK_SHEET_ORDER = [
    "Data_Quality",
    "Airline_Overview",
    "Sentiment_Summary",
    "Positive_Comments",
    "Negative_Comments",
    "Neutral_Comments",
    "Aspect_Summary",
    "Aspect_Positive",
    "Aspect_Negative",
    "Aspect_Neutral",
    "Rating_Summary",
    "Rating_Ranking",
    "Service_Average",
    "Traveller_Type_Summary",
    "Traveller_Sentiment",
    "Traveller_Ratings",
    "Monthly_Trends",
    "Quarterly_Trends",
    "Yearly_Trends",
    "Top_Words",
    "Top_Bigrams",
    "Top_Trigrams",
    "Positive_Terms",
    "Negative_Terms",
    "Neutral_Terms",
    "Sentiment_Rating_Comparison",
]


def _flatten_list_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Excel can't store Python lists/tuples in a cell; join them into a
    readable string so no data is silently dropped."""
    df = df.copy()
    for col in df.columns:
        if df[col].apply(lambda v: isinstance(v, (list, tuple))).any():
            df[col] = df[col].apply(lambda v: ", ".join(map(str, v)) if isinstance(v, (list, tuple)) else v)
    return df


def write_workbook(sheets: dict[str, pd.DataFrame], output_path: Path, sheet_order: list[str] | None = None) -> None:
    """Write every non-empty sheet in `sheets` to one .xlsx file. Sheets
    missing from `sheets` or that are empty DataFrames are skipped with a
    warning, never raising."""
    logger = get_logger()
    ensure_dir(output_path.parent)
    ordered_names = sheet_order or list(sheets.keys())

    try:
        with pd.ExcelWriter(output_path, engine="xlsxwriter") as writer:
            written_any = False
            for name in ordered_names:
                df = sheets.get(name)
                if df is None or (isinstance(df, pd.DataFrame) and df.empty):
                    logger.warning("Skipping empty/missing sheet: %s", name)
                    continue
                try:
                    safe_df = _flatten_list_columns(df) if isinstance(df, pd.DataFrame) else df
                    safe_df.to_excel(writer, sheet_name=excel_sheet_name(name), index=False)
                    written_any = True
                except Exception as exc:  # noqa: BLE001
                    logger.error("Failed to write sheet '%s': %s", name, exc, exc_info=True)
            if not written_any:
                pd.DataFrame({"note": ["No data available"]}).to_excel(writer, sheet_name="empty", index=False)
        logger.info("Workbook written: %s", output_path)
    except Exception as exc:  # noqa: BLE001
        logger.error("Failed to write workbook %s: %s", output_path, exc, exc_info=True)


def export_main_workbook(sheets: dict[str, pd.DataFrame], output_path: Path) -> None:
    write_workbook(sheets, output_path, sheet_order=MAIN_WORKBOOK_SHEET_ORDER)


def export_aspect_level_workbook(aspect_df: pd.DataFrame, output_path: Path) -> None:
    write_workbook({"Aspect_Level_Reviews": aspect_df}, output_path)


def export_sentiment_rating_comparison_workbook(
    comparison_df: pd.DataFrame, correlation_df: pd.DataFrame, examples_df: pd.DataFrame, output_path: Path
) -> None:
    write_workbook(
        {
            "Comparison_Detail": comparison_df,
            "Correlation_Summary": correlation_df,
            "Inconsistent_Examples": examples_df,
        },
        output_path,
    )


def export_processed_data(
    cleaned_df: pd.DataFrame, aspect_df: pd.DataFrame, monthly_df: pd.DataFrame, output_dir: Path
) -> None:
    """Write outputs/processed_data/*.parquet and cleaned_reviews.csv."""
    logger = get_logger()
    ensure_dir(output_dir)

    # Parquet keeps list-valued columns (comment_tokens, comment_lemmas, ...)
    # natively, which --use-cached-data relies on. CSV can't store lists, so
    # that export uses a flattened (comma-joined) copy instead.
    try:
        cleaned_df.to_parquet(output_dir / "cleaned_reviews.parquet", index=False)
    except Exception as exc:  # noqa: BLE001
        logger.error("Failed to write cleaned_reviews.parquet: %s", exc, exc_info=True)
    try:
        _flatten_list_columns(cleaned_df).to_csv(output_dir / "cleaned_reviews.csv", index=False, encoding="utf-8-sig")
    except Exception as exc:  # noqa: BLE001
        logger.error("Failed to write cleaned_reviews.csv: %s", exc, exc_info=True)

    try:
        if not aspect_df.empty:
            aspect_df.to_parquet(output_dir / "aspect_level_reviews.parquet", index=False)
    except Exception as exc:  # noqa: BLE001
        logger.error("Failed to write aspect_level_reviews.parquet: %s", exc, exc_info=True)

    try:
        if not monthly_df.empty:
            monthly_df.to_parquet(output_dir / "monthly_metrics.parquet", index=False)
    except Exception as exc:  # noqa: BLE001
        logger.error("Failed to write monthly_metrics.parquet: %s", exc, exc_info=True)

    logger.info("Processed data files written to %s", output_dir)
