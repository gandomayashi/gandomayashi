"""Validate numeric rating columns (seat_comfort, cabin_staff_service, ...)
against the configured valid range and produce an auditable invalid-values report.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.config import RATING_COLUMNS, VALID_RATING_MAX, VALID_RATING_MIN, get_output_folder, setup_logging

logger = setup_logging()

_NA_TEXT_VALUES = {"n/a", "na", "none", "null", "-", "--", ""}


def coerce_rating_to_numeric(series: pd.Series) -> pd.Series:
    """مقادیر متنی مثل N/A، None، - را به NaN و بقیه را به عدد تبدیل می‌کند."""
    text_series = series.astype(str).str.strip().str.lower()
    is_na_text = text_series.isin(_NA_TEXT_VALUES)
    cleaned = series.mask(is_na_text)
    return pd.to_numeric(cleaned, errors="coerce")


def validate_ratings(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """امتیازات را نسبت به بازه‌ی معتبر (پیش‌فرض ۱ تا ۵) اعتبارسنجی می‌کند.

    مقادیر صفر به‌طور خودکار حذف نمی‌شوند (چون ممکن است به معنای «بدون امتیاز»
    باشند)؛ چون صفر کمتر از VALID_RATING_MIN=۱ است، طبق قاعده‌ی بازه، «خارج از
    بازه» ثبت و NaN می‌شود، اما دلیلش در invalid_rows مشخص است و قابل بازبینی است.

    خروجی:
        df: دیتافریم با نسخه‌ی عددیِ اعتبارسنجی‌شده‌ی هر ستون امتیازی (مقادیر
            نامعتبر NaN شده‌اند) به‌علاوه‌ی ستون valid_rating_count.
        invalid_df: جدول جداگانه‌ی تمام مقادیر نامعتبر، برای بازبینی دستی.
    """
    df = df.copy()
    invalid_records: list[dict] = []

    present_rating_columns = [c for c in RATING_COLUMNS if c in df.columns]

    for column in present_rating_columns:
        numeric = coerce_rating_to_numeric(df[column])

        out_of_range_mask = numeric.notna() & ((numeric < VALID_RATING_MIN) | (numeric > VALID_RATING_MAX))
        non_numeric_mask = numeric.isna() & df[column].notna()

        for idx in df.index[out_of_range_mask]:
            invalid_records.append({
                "review_id": df.at[idx, "review_id"] if "review_id" in df.columns else idx,
                "airline_name": df.at[idx, "airline_name"] if "airline_name" in df.columns else "",
                "rating_column": column,
                "raw_value": df.at[idx, column],
                "reason": f"خارج از بازه‌ی معتبر ({VALID_RATING_MIN} تا {VALID_RATING_MAX})",
            })

        for idx in df.index[non_numeric_mask]:
            invalid_records.append({
                "review_id": df.at[idx, "review_id"] if "review_id" in df.columns else idx,
                "airline_name": df.at[idx, "airline_name"] if "airline_name" in df.columns else "",
                "rating_column": column,
                "raw_value": df.at[idx, column],
                "reason": "غیرعددی/غیرقابل‌تبدیل",
            })

        df[column] = numeric.mask(out_of_range_mask | non_numeric_mask)

    df["valid_rating_count"] = df[present_rating_columns].notna().sum(axis=1) if present_rating_columns else 0

    invalid_df = pd.DataFrame(invalid_records)
    logger.info(
        "اعتبارسنجی امتیازات پایان یافت: %d مقدار نامعتبر در %d ستون شناسایی شد.",
        len(invalid_df), len(present_rating_columns),
    )

    return df, invalid_df


def save_invalid_ratings(invalid_df: pd.DataFrame, output_dir: Path | str | None = None) -> Path:
    output_dir = Path(output_dir) if output_dir else get_output_folder()
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "invalid_ratings.xlsx"

    frame = invalid_df if not invalid_df.empty else pd.DataFrame({"info": ["هیچ امتیاز نامعتبری پیدا نشد"]})
    frame.to_excel(output_path, index=False)

    logger.info("گزارش امتیازات نامعتبر ذخیره شد: %s", output_path)
    return output_path


if __name__ == "__main__":
    from src.data_loader import load_all_reviews

    reviews_df, _ = load_all_reviews()
    if reviews_df.empty:
        print("داده‌ای برای اعتبارسنجی پیدا نشد.")
    else:
        validated_df, invalid_ratings_df = validate_ratings(reviews_df)
        save_invalid_ratings(invalid_ratings_df)
        print(f"{len(invalid_ratings_df)} مقدار امتیاز نامعتبر پیدا شد.")
