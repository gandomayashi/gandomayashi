"""Core pipeline: load one airline's reviews, analyze, and save all outputs.

Used by both main.py (single file, CLI) and run_all.py (batch over many files).
"""

from pathlib import Path

import config
from analysis import analyze_reviews, build_summary_table
from data_io import load_reviews, save_outputs
from date_utils import parse_date_column
from trend_analysis import build_feature_trend_table, plot_feature_trends
from visualization import generate_wordcloud, plot_top_features


def resolve_date_column(df, requested: str | None) -> str | None:
    """نام ستون تاریخ را برمی‌گرداند: یا همانی که کاربر داده، یا اولین گزینه‌ی
    موجود از config.DATE_COLUMN_CANDIDATES."""
    if requested:
        return requested if requested in df.columns else None
    for candidate in config.DATE_COLUMN_CANDIDATES:
        if candidate in df.columns:
            return candidate
    return None


def run_pipeline(
    input_path,
    output_dir,
    text_column: str | None = None,
    date_column: str | None = None,
    trend_freq: str = "Q",
    airline_name: str = config.AIRLINE_NAME,
):
    """کل تحلیل را برای یک فایل اکسل نظرات اجرا و همه‌ی خروجی‌ها را در output_dir ذخیره می‌کند."""
    df, text_column = load_reviews(input_path, text_column)
    print(f"{len(df)} نظر از «{input_path}» خوانده شد (ستون متن: {text_column}).")

    resolved_date_column = resolve_date_column(df, date_column)
    if resolved_date_column:
        df["_parsed_review_date"] = parse_date_column(df[resolved_date_column])
        if df["_parsed_review_date"].notna().any():
            print(f"ستون تاریخ «{resolved_date_column}» برای تحلیل روند زمانی استفاده شد.")
            resolved_date_column = "_parsed_review_date"
        else:
            print(f"[هشدار] هیچ مقداری در ستون «{resolved_date_column}» به تاریخ قابل تبدیل نبود؛ تحلیل روند زمانی رد شد.")
            resolved_date_column = None
    else:
        print("[هشدار] ستون تاریخ پیدا نشد؛ تحلیل روند زمانی رد شد.")

    details_df = analyze_reviews(df, text_column, date_column=resolved_date_column)
    print(f"{len(details_df)} اشاره به ویژگی‌های خدمات در نظرات پیدا شد.")

    summary_df = build_summary_table(details_df)

    trend_df = None
    if resolved_date_column:
        try:
            trend_df = build_feature_trend_table(details_df, freq=trend_freq)
        except ValueError as error:
            print(f"[هشدار] {error}")

    save_outputs(details_df, summary_df, output_dir, trend_df=trend_df)

    strengths_freq = dict(zip(
        summary_df.loc[summary_df["final_label"] == "نقطه قوت", "feature"],
        summary_df.loc[summary_df["final_label"] == "نقطه قوت", "positive_count"],
    ))
    weaknesses_freq = dict(zip(
        summary_df.loc[summary_df["final_label"] == "نقطه ضعف", "feature"],
        summary_df.loc[summary_df["final_label"] == "نقطه ضعف", "negative_count"],
    ))

    output_dir = Path(output_dir)

    generate_wordcloud(strengths_freq, output_dir / "wordcloud_strengths.png", f"نقاط قوت {airline_name}")
    generate_wordcloud(weaknesses_freq, output_dir / "wordcloud_weaknesses.png", f"نقاط ضعف {airline_name}")
    plot_top_features(summary_df, output_dir)

    if trend_df is not None and not trend_df.empty:
        plot_feature_trends(trend_df, output_dir)

    print("\n=== خلاصه ویژگی‌ها ===")
    print(summary_df.to_string(index=False))

    return summary_df
