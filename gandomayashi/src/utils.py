"""Small shared helpers used across multiple pipeline stages."""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

SUPPORTED_EXTENSIONS = {".xlsx", ".xls", ".csv"}
TEMP_FILE_PREFIX = "~$"


def discover_input_files(folder: Path) -> list[Path]:
    """تمام فایل‌های معتبر (.xlsx/.xls/.csv) پوشه را پیدا می‌کند؛ فایل‌های موقت اکسل (پیشوند ~$) نادیده گرفته می‌شوند."""
    folder = Path(folder)
    if not folder.exists():
        return []

    return [
        path
        for path in sorted(folder.iterdir())
        if path.is_file()
        and path.suffix.lower() in SUPPORTED_EXTENSIONS
        and not path.name.startswith(TEMP_FILE_PREFIX)
    ]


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


def read_any_table(path: Path) -> pd.DataFrame:
    """یک فایل xlsx/xls/csv را می‌خواند (برای اکسل، اولین شیت)."""
    suffix = path.suffix.lower()

    if suffix == ".csv":
        return read_csv_with_fallback(path)

    if suffix in (".xlsx", ".xls"):
        excel_file = pd.ExcelFile(path)
        return excel_file.parse(sheet_name=excel_file.sheet_names[0])

    raise ValueError(f"فرمت پشتیبانی‌نشده: {suffix}")


def normalize_column_name(name: str) -> str:
    """نام ستون را استاندارد می‌کند: lowercase، حذف فاصله‌ی ابتدا/انتها، جایگزینی
    فاصله/خط‌تیره با underscore، حذف کاراکترهای غیرمجاز، حذف underscore تکراری."""
    text = str(name).strip().lower()
    text = re.sub(r"[\s\-]+", "_", text)
    text = re.sub(r"[^\w]", "", text)
    text = re.sub(r"_+", "_", text).strip("_")
    return text
