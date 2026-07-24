"""Load and standardize raw Skytrax review files from the configured input folder.

Every file in the input folder becomes part of one combined DataFrame with
consistent column names plus airline_name / source_file / review_id columns.
A single unreadable file is logged and skipped, never stops the whole load.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd

from src.config import COLUMN_ALIASES, get_input_folder, setup_logging
from src.utils import discover_input_files, normalize_column_name, read_any_table

logger = setup_logging()


def standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """نام ستون‌ها را نرمال (lowercase/underscore) کرده و نام‌های مشابه را به نام استاندارد نگاشت می‌کند."""
    df = df.copy()
    df.columns = [normalize_column_name(c) for c in df.columns]

    rename_map = {col: COLUMN_ALIASES[col] for col in df.columns if col in COLUMN_ALIASES}
    if rename_map:
        df = df.rename(columns=rename_map)

    # اگر بعد از نگاشت چند ستون هم‌نام شدند (مثلاً هم review و هم review_text به
    # comment نگاشت شدند)، فقط اولین ستون نگه داشته می‌شود.
    if df.columns.duplicated().any():
        duplicated = df.columns[df.columns.duplicated()].unique().tolist()
        logger.warning("بعد از نگاشت نام ستون‌ها، این ستون‌ها تکراری شدند و فقط اولین نسخه نگه داشته شد: %s", duplicated)
        df = df.loc[:, ~df.columns.duplicated(keep="first")]

    return df


def guess_airline_name(path: Path, df: pd.DataFrame) -> str:
    """نام استاندارد ایرلاین را برمی‌گرداند: اول از ستون airline، وگرنه از نام فایل."""
    for candidate_column in ("airline", "airline_name"):
        if candidate_column in df.columns:
            values = df[candidate_column].dropna().astype(str).str.strip()
            values = values[values != ""]
            if not values.empty:
                most_common = values.value_counts().idxmax()
                if values.nunique() > 1:
                    logger.warning(
                        "فایل «%s» بیش از یک مقدار متفاوت در ستون airline دارد؛ پرتکرارترین مقدار «%s» استفاده شد.",
                        path.name, most_common,
                    )
                return most_common

    stem = path.stem
    for suffix in ("_reviews", "_review", "-reviews", "-review"):
        if stem.lower().endswith(suffix):
            stem = stem[: -len(suffix)]
            break
    return stem.replace("_", " ").replace("-", " ").strip().title()


def make_review_id(airline_name: str, row_index: int, date_value, comment_text) -> str:
    """شناسه‌ی یکتای هر نظر: اسلاگ ایرلاین + شماره ردیف + تاریخ + هش کوتاه متن نظر."""
    airline_slug = "".join(ch if ch.isalnum() else "_" for ch in airline_name.lower()).strip("_")
    date_part = str(date_value) if pd.notna(date_value) else "nodate"
    text_hash = hashlib.md5(str(comment_text).encode("utf-8")).hexdigest()[:10]
    return f"{airline_slug}_{row_index:06d}_{date_part}_{text_hash}"


def load_one_file(path: Path) -> tuple[pd.DataFrame | None, dict]:
    """یک فایل را می‌خواند، ستون‌ها را استاندارد می‌کند و ستون‌های ردیابی را اضافه می‌کند."""
    log_entry = {
        "file_name": path.name,
        "status": "ok",
        "airline_name": "",
        "n_rows": 0,
        "error": "",
    }

    try:
        raw_df = read_any_table(path)
    except Exception as error:
        logger.error("خواندن فایل «%s» شکست خورد: %s", path.name, error)
        log_entry["status"] = "error"
        log_entry["error"] = str(error)
        return None, log_entry

    df = standardize_columns(raw_df)
    airline_name = guess_airline_name(path, df)

    date_column = "date_flown" if "date_flown" in df.columns else None
    comment_column = "comment" if "comment" in df.columns else None

    df["airline_name"] = airline_name
    df["source_file"] = path.name
    df["review_id"] = [
        make_review_id(
            airline_name,
            i,
            df[date_column].iloc[i] if date_column else None,
            df[comment_column].iloc[i] if comment_column else "",
        )
        for i in range(len(df))
    ]

    log_entry["n_rows"] = len(df)
    log_entry["airline_name"] = airline_name
    logger.info("«%s» -> ایرلاین «%s»، %d ردیف بارگذاری شد.", path.name, airline_name, len(df))

    return df, log_entry


def load_all_reviews(input_folder: Path | str | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """تمام فایل‌های پوشه‌ی ورودی را می‌خواند و در یک DataFrame واحد ترکیب می‌کند.

    خروجی: (داده‌ی ترکیبی همه‌ی ایرلاین‌ها، جدول لاگ بارگذاری هر فایل)
    """
    folder = Path(input_folder) if input_folder else get_input_folder()
    files = discover_input_files(folder)

    if not files:
        logger.warning("هیچ فایل معتبری در «%s» پیدا نشد.", folder)
        return pd.DataFrame(), pd.DataFrame()

    frames: list[pd.DataFrame] = []
    log_rows: list[dict] = []

    for path in files:
        df, log_entry = load_one_file(path)
        log_rows.append(log_entry)
        if df is not None:
            frames.append(df)

    if not frames:
        logger.error("هیچ فایلی با موفقیت خوانده نشد.")
        return pd.DataFrame(), pd.DataFrame(log_rows)

    combined = pd.concat(frames, ignore_index=True, sort=False)
    logger.info("در مجموع %d نظر از %d فایل (از %d فایل موجود) بارگذاری شد.", len(combined), len(frames), len(files))

    return combined, pd.DataFrame(log_rows)


if __name__ == "__main__":
    reviews_df, load_log_df = load_all_reviews()
    if reviews_df.empty:
        print("هیچ نظری بارگذاری نشد؛ لاگ فایل‌ها را بررسی کنید.")
    else:
        print(f"{len(reviews_df)} نظر از {len(reviews_df['airline_name'].unique())} ایرلاین بارگذاری شد.")
    print("\nلاگ بارگذاری فایل‌ها:")
    print(load_log_df.to_string(index=False))
