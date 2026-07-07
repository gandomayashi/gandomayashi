"""Aspect-based sentiment analysis pipeline for airline reviews.

Usage:
    python main.py
    python main.py --input other_airline_reviews.xlsx --output-dir outputs/other_airline

برای اجرای دسته‌ای روی چند فایل اکسل هم‌زمان، به run_all.py نگاه کنید.
"""

import argparse

import config
from pipeline import run_pipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Aspect-based sentiment analysis for airline reviews")
    parser.add_argument("--input", default=str(config.INPUT_FILE), help="مسیر فایل اکسل ورودی")
    parser.add_argument("--output-dir", default=str(config.OUTPUT_DIR), help="پوشه‌ی خروجی")
    parser.add_argument("--text-column", default=None, help="نام ستون متن نظر (پیش‌فرض: comment یا اولین ستون)")
    parser.add_argument(
        "--date-column", default=None,
        help="نام ستون تاریخ برای تحلیل روند زمانی (پیش‌فرض: تشخیص خودکار از میان "
             + ", ".join(config.DATE_COLUMN_CANDIDATES),
    )
    parser.add_argument(
        "--trend-freq", default="Q", choices=["M", "Q", "Y"],
        help="دوره‌ی زمانی برای روند: M=ماهانه، Q=فصلی (پیش‌فرض)، Y=سالانه",
    )
    parser.add_argument("--airline-name", default=config.AIRLINE_NAME, help="نام ایرلاین (فقط برای عنوان نمودارها)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_pipeline(
        input_path=args.input,
        output_dir=args.output_dir,
        text_column=args.text_column,
        date_column=args.date_column,
        trend_freq=args.trend_freq,
        airline_name=args.airline_name,
    )


if __name__ == "__main__":
    main()
