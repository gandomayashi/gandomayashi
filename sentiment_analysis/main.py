"""Aspect-based sentiment analysis pipeline for airline reviews.

Usage:
    python main.py
    python main.py --input other_airline_reviews.xlsx --output-dir outputs/other_airline
"""

import argparse
from pathlib import Path

import config
from analysis import analyze_reviews, build_summary_table
from data_io import load_reviews, save_outputs
from trend_analysis import build_feature_trend_table, plot_feature_trends
from visualization import generate_wordcloud, plot_top_features


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Aspect-based sentiment analysis for airline reviews")
    parser.add_argument("--input", default=str(config.INPUT_FILE), help="مسیر فایل اکسل ورودی")
    parser.add_argument("--output-dir", default=str(config.OUTPUT_DIR), help="پوشه‌ی خروجی")
    parser.add_argument("--text-column", default=None, help="نام ستون متن نظر (پیش‌فرض: comment یا اولین ستون)")
    parser.add_argument("--date-column", default="date_gregorian", help="نام ستون تاریخ برای تحلیل روند زمانی")
    parser.add_argument(
        "--trend-freq", default="Q", choices=["M", "Q", "Y"],
        help="دوره‌ی زمانی برای روند: M=ماهانه، Q=فصلی (پیش‌فرض)، Y=سالانه",
    )
    parser.add_argument("--airline-name", default=config.AIRLINE_NAME, help="نام ایرلاین (فقط برای عنوان نمودارها)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    df, text_column = load_reviews(args.input, args.text_column)
    print(f"{len(df)} نظر از «{args.input}» خوانده شد (ستون متن: {text_column}).")

    date_column = args.date_column if args.date_column in df.columns else None
    details_df = analyze_reviews(df, text_column, date_column=date_column)
    print(f"{len(details_df)} اشاره به ویژگی‌های خدمات در نظرات پیدا شد.")

    summary_df = build_summary_table(details_df)

    trend_df = None
    if date_column:
        try:
            trend_df = build_feature_trend_table(details_df, freq=args.trend_freq)
        except ValueError as error:
            print(f"[هشدار] {error}")
    else:
        print(f"[هشدار] ستون تاریخ «{args.date_column}» پیدا نشد؛ تحلیل روند زمانی رد شد.")

    save_outputs(details_df, summary_df, args.output_dir, trend_df=trend_df)

    strengths_freq = dict(zip(
        summary_df.loc[summary_df["final_label"] == "نقطه قوت", "feature"],
        summary_df.loc[summary_df["final_label"] == "نقطه قوت", "positive_count"],
    ))
    weaknesses_freq = dict(zip(
        summary_df.loc[summary_df["final_label"] == "نقطه ضعف", "feature"],
        summary_df.loc[summary_df["final_label"] == "نقطه ضعف", "negative_count"],
    ))

    output_dir = Path(args.output_dir)

    generate_wordcloud(strengths_freq, output_dir / "wordcloud_strengths.png", f"نقاط قوت {args.airline_name}")
    generate_wordcloud(weaknesses_freq, output_dir / "wordcloud_weaknesses.png", f"نقاط ضعف {args.airline_name}")
    plot_top_features(summary_df, output_dir)

    if trend_df is not None and not trend_df.empty:
        plot_feature_trends(trend_df, output_dir)

    print("\n=== خلاصه ویژگی‌ها ===")
    print(summary_df.to_string(index=False))


if __name__ == "__main__":
    main()
