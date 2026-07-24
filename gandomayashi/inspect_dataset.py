"""Stage 1 diagnostic script: inspect every raw Skytrax airline review file
before any cleaning happens.

اجرا:
    python inspect_dataset.py
    python inspect_dataset.py --input-folder "D:/projects/skytrax/gandomayashi"
    python inspect_dataset.py --sample-rows 10 --output-file outputs/data_inspection_report.xlsx

خروجی:
    outputs/data_inspection_report.xlsx  (شیت‌ها: file_summary, column_summary,
    missing_values, rating_ranges, date_ranges, categorical_values,
    duplicate_summary, schema_comparison, errors)
    logs/airline_analysis.log
"""

from __future__ import annotations

import argparse
import difflib
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from src.config import (
    ALL_EXPECTED_COLUMNS,
    RATING_COLUMNS,
    VALID_RATING_MAX,
    VALID_RATING_MIN,
    get_input_folder,
    get_output_folder,
    setup_logging,
)

SUPPORTED_EXTENSIONS = {".xlsx", ".xls", ".csv"}
TEMP_FILE_PREFIX = "~$"
SAMPLE_VALUE_LIMIT = 8

logger = setup_logging()


@dataclass
class LoadedFile:
    """یک فایل ورودی که با موفقیت خوانده شده و آماده‌ی بازرسی است."""

    path: Path
    file_format: str
    sheet_names: list[str]
    used_sheet: str | None
    df: pd.DataFrame


@dataclass
class InspectionResult:
    """تجمیع تمام جدول‌های میانی که در پایان به شیت‌های اکسل تبدیل می‌شوند."""

    file_summary: list[dict[str, Any]] = field(default_factory=list)
    column_summary: list[dict[str, Any]] = field(default_factory=list)
    missing_values: list[dict[str, Any]] = field(default_factory=list)
    rating_ranges: list[dict[str, Any]] = field(default_factory=list)
    date_ranges: list[dict[str, Any]] = field(default_factory=list)
    categorical_values: list[dict[str, Any]] = field(default_factory=list)
    duplicate_summary: list[dict[str, Any]] = field(default_factory=list)
    schema_comparison: list[dict[str, Any]] = field(default_factory=list)
    errors: list[dict[str, Any]] = field(default_factory=list)


def discover_input_files(folder: Path) -> list[Path]:
    """تمام فایل‌های معتبر پوشه را پیدا می‌کند؛ فایل‌های موقت اکسل (پیشوند ~$) نادیده گرفته می‌شوند."""
    if not folder.exists():
        logger.error("پوشه‌ی ورودی پیدا نشد: %s", folder)
        return []

    files = [
        path
        for path in sorted(folder.iterdir())
        if path.is_file()
        and path.suffix.lower() in SUPPORTED_EXTENSIONS
        and not path.name.startswith(TEMP_FILE_PREFIX)
    ]
    logger.info("%d فایل معتبر در «%s» پیدا شد.", len(files), folder)
    return files


def read_csv_with_fallback(path: Path) -> pd.DataFrame:
    """چند encoding رایج را برای فایل‌های CSV به‌ترتیب امتحان می‌کند."""
    encodings = ["utf-8-sig", "utf-8", "cp1252", "latin1"]
    last_error: Exception | None = None

    for encoding in encodings:
        try:
            return pd.read_csv(path, encoding=encoding)
        except (UnicodeDecodeError, UnicodeError) as error:
            last_error = error
            continue

    raise ValueError(
        f"خواندن CSV با هیچ‌کدام از encoding های امتحان‌شده ممکن نشد: {encodings}"
    ) from last_error


def load_file(path: Path) -> LoadedFile:
    """یک فایل را بسته به فرمتش می‌خواند و متادیتای شیت (برای اکسل) را هم برمی‌گرداند."""
    suffix = path.suffix.lower()

    if suffix == ".csv":
        df = read_csv_with_fallback(path)
        return LoadedFile(path=path, file_format="csv", sheet_names=[], used_sheet=None, df=df)

    if suffix in (".xlsx", ".xls"):
        excel_file = pd.ExcelFile(path)
        sheet_names = excel_file.sheet_names
        used_sheet = sheet_names[0]
        df = excel_file.parse(sheet_name=used_sheet)
        return LoadedFile(
            path=path,
            file_format=suffix.lstrip("."),
            sheet_names=list(sheet_names),
            used_sheet=used_sheet,
            df=df,
        )

    raise ValueError(f"فرمت پشتیبانی‌نشده: {suffix}")


def guess_airline_name(path: Path, df: pd.DataFrame) -> str:
    """اگر ستون airline موجود بود از آن، وگرنه از نام فایل نام ایرلاین را استخراج می‌کند."""
    for candidate_column in ("airline", "airline_name", "Airline"):
        if candidate_column in df.columns:
            values = df[candidate_column].dropna().unique()
            if len(values) > 0:
                return str(values[0])

    stem = path.stem
    for suffix in ("_reviews", "_review", "-reviews", "-review"):
        if stem.lower().endswith(suffix):
            stem = stem[: -len(suffix)]
            break
    return stem.replace("_", " ").replace("-", " ").strip()


def inspect_file_summary(loaded: LoadedFile, airline_name: str, result: InspectionResult) -> None:
    df = loaded.df
    result.file_summary.append({
        "file_name": loaded.path.name,
        "airline_name_guess": airline_name,
        "file_format": loaded.file_format,
        "file_size_kb": round(loaded.path.stat().st_size / 1024, 1),
        "sheet_names": ", ".join(loaded.sheet_names) if loaded.sheet_names else "-",
        "used_sheet": loaded.used_sheet or "-",
        "n_rows": len(df),
        "n_columns": df.shape[1],
        "read_status": "ok",
    })


def inspect_columns(loaded: LoadedFile, airline_name: str, result: InspectionResult) -> None:
    df = loaded.df
    n_rows = len(df)

    for column in df.columns:
        series = df[column]
        non_null_count = int(series.notna().sum())
        null_count = int(series.isna().sum())
        null_percentage = round(100 * null_count / n_rows, 2) if n_rows else 0.0
        n_unique = int(series.nunique(dropna=True))

        sample_values = series.dropna().unique()[:SAMPLE_VALUE_LIMIT]
        sample_text = ", ".join(str(v) for v in sample_values)

        result.column_summary.append({
            "file_name": loaded.path.name,
            "airline_name_guess": airline_name,
            "column_name": column,
            "dtype": str(series.dtype),
            "non_null_count": non_null_count,
            "null_count": null_count,
            "null_percentage": null_percentage,
            "n_unique": n_unique,
            "sample_values": sample_text,
        })

        if null_count > 0:
            result.missing_values.append({
                "file_name": loaded.path.name,
                "airline_name_guess": airline_name,
                "column_name": column,
                "missing_count": null_count,
                "missing_percentage": null_percentage,
            })


def inspect_rating_ranges(loaded: LoadedFile, airline_name: str, result: InspectionResult) -> None:
    df = loaded.df
    for column in RATING_COLUMNS:
        if column not in df.columns:
            continue

        raw = df[column]
        numeric = pd.to_numeric(raw, errors="coerce")

        non_numeric_mask = numeric.isna() & raw.notna()
        below_min_mask = numeric < VALID_RATING_MIN
        above_max_mask = numeric > VALID_RATING_MAX
        zero_mask = numeric == 0

        result.rating_ranges.append({
            "file_name": loaded.path.name,
            "airline_name_guess": airline_name,
            "rating_column": column,
            "count_valid_numeric": int(numeric.notna().sum()),
            "count_non_numeric": int(non_numeric_mask.sum()),
            "min_value": float(numeric.min()) if numeric.notna().any() else None,
            "max_value": float(numeric.max()) if numeric.notna().any() else None,
            "mean_value": round(float(numeric.mean()), 2) if numeric.notna().any() else None,
            "count_zero": int(zero_mask.sum()),
            "count_below_valid_min": int(below_min_mask.sum()),
            "count_above_valid_max": int(above_max_mask.sum()),
        })


def parse_date_flown_preview(series: pd.Series) -> tuple[pd.Series, list[str]]:
    """تلاش اولیه (فقط برای گزارش بازرسی، نه پایپ‌لاین نهایی) برای پارس تاریخ‌های
    با فرمت‌های رایج Skytrax (مثل ``January 2024`` یا ``2024-01-15``)."""
    parsed = pd.to_datetime(series, errors="coerce")

    still_missing = parsed.isna() & series.notna()
    if still_missing.any():
        fallback = pd.to_datetime(series[still_missing], format="%B %Y", errors="coerce")
        parsed.loc[still_missing] = fallback

    still_missing = parsed.isna() & series.notna()
    unparsed_samples = series[still_missing].astype(str).unique()[:SAMPLE_VALUE_LIMIT].tolist()

    return parsed, unparsed_samples


def inspect_date_column(loaded: LoadedFile, airline_name: str, result: InspectionResult) -> None:
    df = loaded.df
    if "date_flown" not in df.columns:
        return

    raw_series = df["date_flown"]
    parsed, unparsed_samples = parse_date_flown_preview(raw_series)

    n_valid = int(parsed.notna().sum())
    n_invalid = int(raw_series.notna().sum() - n_valid)
    raw_samples = raw_series.dropna().astype(str).unique()[:SAMPLE_VALUE_LIMIT].tolist()

    result.date_ranges.append({
        "file_name": loaded.path.name,
        "airline_name_guess": airline_name,
        "min_date": parsed.min(),
        "max_date": parsed.max(),
        "n_valid_dates": n_valid,
        "n_invalid_dates": n_invalid,
        "sample_raw_values": ", ".join(raw_samples),
        "unparsed_sample_values": ", ".join(unparsed_samples),
    })


def inspect_categorical_columns(loaded: LoadedFile, airline_name: str, result: InspectionResult) -> None:
    df = loaded.df
    for column in ("type_of_traveller", "seat_type"):
        if column not in df.columns:
            continue

        value_counts = df[column].value_counts(dropna=True).head(SAMPLE_VALUE_LIMIT)
        for value, count in value_counts.items():
            result.categorical_values.append({
                "file_name": loaded.path.name,
                "airline_name_guess": airline_name,
                "column_name": column,
                "value": value,
                "count": int(count),
            })


def inspect_duplicates(loaded: LoadedFile, airline_name: str, result: InspectionResult) -> None:
    df = loaded.df
    n_exact_duplicate_rows = int(df.duplicated(keep="first").sum())

    n_duplicate_comments = 0
    if "comment" in df.columns:
        comment_series = df["comment"].dropna().astype(str).str.strip()
        n_duplicate_comments = int(comment_series.duplicated(keep="first").sum())

    result.duplicate_summary.append({
        "file_name": loaded.path.name,
        "airline_name_guess": airline_name,
        "n_rows": len(df),
        "n_exact_duplicate_rows": n_exact_duplicate_rows,
        "n_duplicate_comment_texts": n_duplicate_comments,
    })


def normalize_column_name(name: str) -> str:
    return str(name).strip().lower().replace(" ", "_").replace("-", "_")


def inspect_schema(loaded_files: list[LoadedFile], result: InspectionResult) -> None:
    """ستون‌های مشترک/غیرمشترک بین فایل‌ها و شباهت‌های احتمالی نام‌گذاری را گزارش می‌کند."""
    columns_by_file = {loaded.path.name: set(loaded.df.columns) for loaded in loaded_files}
    if not columns_by_file:
        return

    all_columns = sorted(set().union(*columns_by_file.values()))
    common_columns = set.intersection(*columns_by_file.values())

    for column in all_columns:
        files_with_column = [name for name, cols in columns_by_file.items() if column in cols]
        files_without_column = [name for name in columns_by_file if name not in files_with_column]
        is_common = column in common_columns

        normalized = normalize_column_name(column)
        closest_expected = difflib.get_close_matches(normalized, ALL_EXPECTED_COLUMNS, n=1, cutoff=0.75)
        possible_typo_of = closest_expected[0] if closest_expected and normalized != closest_expected[0] else ""

        result.schema_comparison.append({
            "column_name": column,
            "is_common_to_all_files": is_common,
            "n_files_with_column": len(files_with_column),
            "n_files_without_column": len(files_without_column),
            "files_missing_this_column": "" if is_common else ", ".join(files_without_column),
            "possible_typo_of_expected_column": possible_typo_of,
        })


def inspect_one_file(path: Path, result: InspectionResult) -> LoadedFile | None:
    try:
        loaded = load_file(path)
    except Exception as error:
        logger.error("خواندن فایل «%s» شکست خورد: %s", path.name, error)
        result.errors.append({
            "file_name": path.name,
            "error_type": type(error).__name__,
            "error_message": str(error),
            "traceback": traceback.format_exc(limit=3),
        })
        result.file_summary.append({
            "file_name": path.name,
            "airline_name_guess": "-",
            "file_format": path.suffix.lstrip(".").lower(),
            "file_size_kb": round(path.stat().st_size / 1024, 1) if path.exists() else None,
            "sheet_names": "-",
            "used_sheet": "-",
            "n_rows": None,
            "n_columns": None,
            "read_status": "error",
        })
        return None

    loaded.df.columns = [str(c).strip() for c in loaded.df.columns]
    airline_name = guess_airline_name(path, loaded.df)

    logger.info("در حال بازرسی «%s» (%d ردیف، %d ستون)", path.name, len(loaded.df), loaded.df.shape[1])

    inspect_file_summary(loaded, airline_name, result)
    inspect_columns(loaded, airline_name, result)
    inspect_rating_ranges(loaded, airline_name, result)
    inspect_date_column(loaded, airline_name, result)
    inspect_categorical_columns(loaded, airline_name, result)
    inspect_duplicates(loaded, airline_name, result)

    return loaded


def print_console_preview(loaded: LoadedFile, sample_rows: int) -> None:
    print(f"\n{'=' * 70}")
    print(f"فایل: {loaded.path.name}")
    print(f"فرمت: {loaded.file_format} | شیت‌ها: {loaded.sheet_names or '-'} | شیت استفاده‌شده: {loaded.used_sheet or '-'}")
    print(f"ابعاد: {loaded.df.shape[0]} ردیف × {loaded.df.shape[1]} ستون")
    print(f"ستون‌ها: {list(loaded.df.columns)}")
    print(f"\n{sample_rows} ردیف اول:")
    with pd.option_context("display.max_columns", None, "display.width", 200):
        print(loaded.df.head(sample_rows))


def save_report(result: InspectionResult, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    sheets = {
        "file_summary": result.file_summary,
        "column_summary": result.column_summary,
        "missing_values": result.missing_values,
        "rating_ranges": result.rating_ranges,
        "date_ranges": result.date_ranges,
        "categorical_values": result.categorical_values,
        "duplicate_summary": result.duplicate_summary,
        "schema_comparison": result.schema_comparison,
        "errors": result.errors,
    }

    with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
        for sheet_name, rows in sheets.items():
            frame = pd.DataFrame(rows)
            if frame.empty:
                frame = pd.DataFrame({"info": ["داده‌ای برای این شیت وجود ندارد"]})
            frame.to_excel(writer, sheet_name=sheet_name[:31], index=False)

    logger.info("گزارش بازرسی ذخیره شد: %s", output_path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Inspect raw Skytrax airline review files before cleaning")
    parser.add_argument("--input-folder", default=None, help="پوشه‌ی حاوی فایل‌های خام (پیش‌فرض: از config/settings.yaml)")
    parser.add_argument("--output-file", default=None, help="مسیر فایل خروجی اکسل")
    parser.add_argument("--sample-rows", type=int, default=5, help="تعداد ردیف نمونه برای چاپ در کنسول")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    input_folder = Path(args.input_folder) if args.input_folder else get_input_folder()
    output_path = Path(args.output_file) if args.output_file else get_output_folder() / "data_inspection_report.xlsx"

    logger.info("شروع بازرسی داده‌ها. پوشه‌ی ورودی: %s", input_folder)

    files = discover_input_files(input_folder)
    if not files:
        print(f"هیچ فایل معتبری (.xlsx/.xls/.csv) در «{input_folder}» پیدا نشد.")
        return

    result = InspectionResult()
    loaded_files: list[LoadedFile] = []

    for path in files:
        loaded = inspect_one_file(path, result)
        if loaded is not None:
            loaded_files.append(loaded)
            print_console_preview(loaded, args.sample_rows)

    inspect_schema(loaded_files, result)
    save_report(result, output_path)

    print(f"\n{'=' * 70}")
    print(
        f"{len(files)} فایل بررسی شد، {len(loaded_files)} فایل با موفقیت خوانده شد، "
        f"{len(files) - len(loaded_files)} فایل با خطا مواجه شد."
    )
    print(f"گزارش کامل: {output_path}")

    if result.errors:
        print("\nفایل‌های دارای خطا:")
        for error_row in result.errors:
            print(f"  - {error_row['file_name']}: {error_row['error_message']}")


if __name__ == "__main__":
    main()
