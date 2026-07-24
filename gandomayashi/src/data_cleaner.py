"""General-purpose cleaning: missing-value standardization, exact/near-duplicate
handling, robust date_flown parsing, traveller/seat-type standardization, and
data-quality flag columns. Every dropped row is logged with a reason.
"""

from __future__ import annotations

import re
from datetime import datetime

import numpy as np
import pandas as pd

from src.config import SEAT_TYPE_MAPPING, TRAVELLER_TYPE_MAPPING, get_settings, setup_logging

logger = setup_logging()

_NA_TEXT_VALUES = {"n/a", "na", "none", "null", "-", "--", ""}

_MONTH_YEAR_FORMATS = ("%B %Y", "%b %Y")
_DAY_LEVEL_FORMATS = (
    "%Y-%m-%d",
    "%Y/%m/%d",
    "%d %B %Y",
    "%d %b %Y",
    "%B %d, %Y",
    "%b %d, %Y",
    "%d-%m-%Y",
    "%m/%d/%Y",
)


def standardize_missing_tokens(df: pd.DataFrame) -> pd.DataFrame:
    """رشته‌های خالی و مقادیر شبه‌گمشده (N/A، none، -، ...) را در تمام ستون‌های متنی به NaN تبدیل می‌کند."""
    df = df.copy()
    object_columns = df.select_dtypes(include=["object", "string"]).columns

    for column in object_columns:
        stripped = df[column].astype(str).str.strip()
        is_na = stripped.str.lower().isin(_NA_TEXT_VALUES) | df[column].isna()
        df[column] = stripped.where(~is_na, np.nan)

    return df


def _build_removal_entry(row: pd.Series, reason: str) -> dict:
    return {
        "review_id": row.get("review_id", ""),
        "airline_name": row.get("airline_name", ""),
        "source_file": row.get("source_file", ""),
        "reason": reason,
    }


def drop_fully_empty_rows(df: pd.DataFrame, removal_log: list[dict]) -> pd.DataFrame:
    """ردیف‌هایی که در تمام ستون‌های محتوایی (به‌جز ستون‌های ردیابی) خالی‌اند حذف می‌کند."""
    tracking_columns = {"airline_name", "source_file", "review_id"}
    content_columns = [c for c in df.columns if c not in tracking_columns]
    if not content_columns:
        return df

    empty_mask = df[content_columns].isna().all(axis=1)
    for _, row in df[empty_mask].iterrows():
        removal_log.append(_build_removal_entry(row, "رکورد کاملاً خالی"))

    return df[~empty_mask].reset_index(drop=True)


def remove_exact_duplicate_comments(df: pd.DataFrame, removal_log: list[dict], text_column: str = "comment_clean") -> pd.DataFrame:
    """نظرات با متن دقیقاً یکسان (داخل همان ایرلاین) را حذف می‌کند؛ فقط اولین نمونه نگه داشته می‌شود.

    ستون ``is_duplicate_comment`` قبل از حذف محاسبه می‌شود و به‌عنوان مستندِ
    این‌که پاک‌سازی انجام شده باقی می‌ماند (در خروجی نهایی همیشه False است، چون
    نمونه‌های True حذف شده‌اند).
    """
    df = df.copy()
    if text_column not in df.columns:
        df["is_duplicate_comment"] = False
        return df

    key = df["airline_name"].fillna("") + "||" + df[text_column].fillna("").astype(str).str.strip().str.lower()
    has_text = df[text_column].notna() & (df[text_column].astype(str).str.strip() != "")
    is_duplicate = key.duplicated(keep="first") & has_text

    df["is_duplicate_comment"] = is_duplicate.values

    for _, row in df[is_duplicate].iterrows():
        removal_log.append(_build_removal_entry(row, "نظر تکراری دقیق (متن و ایرلاین یکسان)"))

    return df[~is_duplicate].reset_index(drop=True)


def flag_near_duplicate_comments(df: pd.DataFrame, text_column: str = "comment_clean",
                                  similarity_threshold: int = 92, max_group_size: int = 3000) -> pd.Series:
    """داخل هر ایرلاین، نظراتی که متن‌شان بسیار شبیه (نه دقیقاً یکسان) یک نظر قبلی
    است را با rapidfuzz علامت می‌زند (فقط شناسایی می‌کند، حذف نمی‌کند).

    برای گروه‌های خیلی بزرگ (بیشتر از ``max_group_size``) به‌خاطر کارایی این
    مرحله رد می‌شود و در لاگ هشدار ثبت می‌شود.
    """
    from rapidfuzz import fuzz

    is_near_duplicate = pd.Series(False, index=df.index)
    if text_column not in df.columns or "airline_name" not in df.columns:
        return is_near_duplicate

    for airline, group in df.groupby("airline_name"):
        texts = group[text_column].fillna("").astype(str).tolist()
        index_labels = group.index.tolist()
        n = len(texts)

        if n > max_group_size:
            logger.warning(
                "تشخیص نظرات تقریباً تکراری برای «%s» (%d نظر) به‌خاطر حجم بالا رد شد.",
                airline, n,
            )
            continue

        seen: list[tuple[str, ...]] = []
        for position in range(n):
            text = texts[position]
            if not text.strip():
                continue

            for seen_text in seen:
                if abs(len(text) - len(seen_text)) > 40:
                    continue
                if fuzz.token_sort_ratio(text, seen_text) >= similarity_threshold:
                    is_near_duplicate.loc[index_labels[position]] = True
                    break

            seen.append(text)

    return is_near_duplicate


def _parse_single_date(text: str) -> tuple[pd.Timestamp, str]:
    """یک مقدار خام تاریخ را پارس می‌کند و (تاریخ، دقت) را برمی‌گرداند.

    دقت یکی از day / month / year / unknown است.
    """
    text = text.strip()
    if not text:
        return pd.NaT, "unknown"

    if re.fullmatch(r"\d{4}", text):
        return pd.Timestamp(year=int(text), month=1, day=1), "year"

    match = re.fullmatch(r"(\d{4})[-/](\d{1,2})", text)
    if match:
        year, month = int(match.group(1)), int(match.group(2))
        if 1 <= month <= 12:
            return pd.Timestamp(year=year, month=month, day=1), "month"

    for fmt in _MONTH_YEAR_FORMATS:
        try:
            parsed = datetime.strptime(text, fmt)
            return pd.Timestamp(year=parsed.year, month=parsed.month, day=1), "month"
        except ValueError:
            continue

    for fmt in _DAY_LEVEL_FORMATS:
        try:
            return pd.Timestamp(datetime.strptime(text, fmt)), "day"
        except ValueError:
            continue

    general = pd.to_datetime(text, errors="coerce", dayfirst=False)
    if pd.notna(general):
        return pd.Timestamp(general), "day"

    return pd.NaT, "unknown"


def parse_date_flown(series: pd.Series) -> pd.DataFrame:
    """ستون date_flown را به‌صورت مقاوم پارس می‌کند و دقتِ هر مقدار را هم برمی‌گرداند.

    اگر فقط ماه/سال موجود باشد، روز اول ماه به‌عنوان تاریخ نماینده ثبت می‌شود
    ولی ``date_precision`` این را شفاف می‌کند تا در تحلیل‌های بعدی گمراه‌کننده نباشد.
    """
    parsed_dates: list[pd.Timestamp] = []
    precisions: list[str] = []

    for raw_value in series:
        if pd.isna(raw_value):
            parsed_dates.append(pd.NaT)
            precisions.append("unknown")
            continue

        date_value, precision = _parse_single_date(str(raw_value))
        parsed_dates.append(date_value)
        precisions.append(precision)

    return pd.DataFrame({
        "date_flown_parsed": pd.to_datetime(parsed_dates),
        "date_precision": precisions,
    })


def add_date_derived_columns(df: pd.DataFrame, date_column: str = "date_flown_parsed") -> pd.DataFrame:
    """ستون‌های زمانی مشتق‌شده (سال/ماه/فصل/...) را از ستون تاریخ پارس‌شده می‌سازد."""
    df = df.copy()
    parsed = df[date_column]

    df["flight_year"] = parsed.dt.year
    df["flight_month"] = parsed.dt.month
    df["flight_month_name"] = parsed.dt.strftime("%B")
    df["flight_quarter"] = parsed.dt.quarter
    df["flight_year_month"] = parsed.dt.to_period("M")
    df["flight_year_quarter"] = parsed.dt.to_period("Q")

    return df


def standardize_categorical(series: pd.Series, mapping: dict[str, str]) -> pd.Series:
    """مقادیر یک ستون دسته‌ای را طبق نگاشت استاندارد می‌کند؛ مقادیر ناشناخته (نه گمشده)
    به‌جای حذف، برچسب «Other / Unknown» می‌گیرند و مقادیر واقعاً گمشده NaN می‌مانند."""
    normalized = series.astype(str).str.strip().str.lower()
    mapped = normalized.map(mapping)

    result = mapped.where(mapped.notna(), "Other / Unknown")
    result = result.where(series.notna(), np.nan)
    return result


def build_quality_flags(df: pd.DataFrame, minimum_comment_length: int, near_duplicate_flags: pd.Series) -> pd.DataFrame:
    """ستون‌های کیفیت داده (is_valid_comment, is_near_duplicate, has_valid_date, data_quality_flag) را می‌سازد."""
    df = df.copy()

    if "comment_clean" in df.columns:
        comment_length = df["comment_clean"].fillna("").astype(str).str.strip().str.len()
    else:
        comment_length = pd.Series(0, index=df.index)
    df["is_valid_comment"] = comment_length >= minimum_comment_length

    df["is_near_duplicate"] = near_duplicate_flags.reindex(df.index, fill_value=False)
    df["has_valid_date"] = df["date_flown_parsed"].notna() if "date_flown_parsed" in df.columns else False

    def _flag_row(idx) -> str:
        issues = []
        if not df.at[idx, "is_valid_comment"]:
            issues.append("comment_too_short")
        if df.at[idx, "is_near_duplicate"]:
            issues.append("near_duplicate")
        if not df.at[idx, "has_valid_date"]:
            issues.append("invalid_date")
        if "valid_rating_count" in df.columns and df.at[idx, "valid_rating_count"] == 0:
            issues.append("no_valid_ratings")
        return ",".join(issues) if issues else "ok"

    df["data_quality_flag"] = [_flag_row(idx) for idx in df.index]
    return df


def clean_dataset(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """پایپ‌لاین کامل پاک‌سازی عمومی روی داده‌ی بارگذاری‌شده (و ترجیحاً از قبل
    اعتبارسنجی‌شده‌ی امتیازات با data_validator.validate_ratings).

    خروجی: (دیتافریم پاک‌شده، جدول لاگ رکوردهای حذف‌شده با دلیل هرکدام)
    """
    settings = get_settings()
    minimum_comment_length = settings.get("data", {}).get("minimum_comment_length", 10)

    removal_log: list[dict] = []

    df = standardize_missing_tokens(df)
    df = drop_fully_empty_rows(df, removal_log)

    if "comment" in df.columns:
        df["comment_original"] = df["comment"]
        df["comment_clean"] = (
            df["comment"].astype(str).str.strip().str.replace(r"\s+", " ", regex=True)
        )
        df.loc[df["comment_original"].isna(), "comment_clean"] = np.nan
    else:
        df["comment_original"] = np.nan
        df["comment_clean"] = np.nan

    df = remove_exact_duplicate_comments(df, removal_log)

    if "date_flown" in df.columns:
        date_info = parse_date_flown(df["date_flown"])
        df = pd.concat([df.reset_index(drop=True), date_info.reset_index(drop=True)], axis=1)
    else:
        df["date_flown_parsed"] = pd.NaT
        df["date_precision"] = "unknown"
    df = add_date_derived_columns(df)

    if "type_of_traveller" in df.columns:
        df["type_of_traveller"] = standardize_categorical(df["type_of_traveller"], TRAVELLER_TYPE_MAPPING)

    if "seat_type" in df.columns:
        df["seat_type"] = standardize_categorical(df["seat_type"], SEAT_TYPE_MAPPING)

    near_duplicate_flags = flag_near_duplicate_comments(df)
    df = build_quality_flags(df, minimum_comment_length, near_duplicate_flags)

    removal_log_df = pd.DataFrame(removal_log)
    logger.info(
        "پاک‌سازی پایان یافت: %d ردیف باقی ماند، %d ردیف حذف شد (با دلیل ثبت‌شده).",
        len(df), len(removal_log_df),
    )

    return df, removal_log_df


if __name__ == "__main__":
    from src.data_loader import load_all_reviews
    from src.data_validator import save_invalid_ratings, validate_ratings

    reviews_df, _ = load_all_reviews()
    if reviews_df.empty:
        print("داده‌ای برای پاک‌سازی پیدا نشد.")
    else:
        validated_df, invalid_ratings_df = validate_ratings(reviews_df)
        save_invalid_ratings(invalid_ratings_df)

        cleaned_df, removal_log_df = clean_dataset(validated_df)
        print(f"{len(cleaned_df)} ردیف بعد از پاک‌سازی باقی ماند (از {len(reviews_df)} ردیف اولیه).")
        print(f"{len(removal_log_df)} ردیف حذف شد:")
        if not removal_log_df.empty:
            print(removal_log_df["reason"].value_counts().to_string())
