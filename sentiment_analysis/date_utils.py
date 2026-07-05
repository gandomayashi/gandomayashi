"""Parsing review dates that may be Gregorian or Jalali (Persian calendar) text."""

import re

import jdatetime
import pandas as pd

from text_utils import normalize_persian_text

_PERSIAN_MONTHS = {
    "فروردین": 1, "اردیبهشت": 2, "خرداد": 3, "تیر": 4, "مرداد": 5, "شهریور": 6,
    "مهر": 7, "آبان": 8, "آذر": 9, "دی": 10, "بهمن": 11, "اسفند": 12,
}
_JALALI_PATTERN = re.compile(r"(\d{1,2})\s+(" + "|".join(_PERSIAN_MONTHS) + r")\s+(\d{3,4})")


def _parse_jalali(text: str):
    normalized = normalize_persian_text(text)
    match = _JALALI_PATTERN.search(normalized)
    if not match:
        return None

    day, month_name, year = match.groups()
    try:
        return jdatetime.date(int(year), _PERSIAN_MONTHS[month_name], int(day)).togregorian()
    except ValueError:
        return None


def parse_date_value(value):
    """یک مقدار تاریخ (میلادی یا شمسی، رشته یا datetime) را به Timestamp میلادی تبدیل می‌کند."""
    if pd.isna(value):
        return pd.NaT

    if isinstance(value, pd.Timestamp):
        return value

    parsed = pd.to_datetime(value, errors="coerce")
    if pd.notna(parsed):
        return parsed

    jalali_result = _parse_jalali(str(value))
    if jalali_result is not None:
        return pd.Timestamp(jalali_result)

    return pd.NaT


def parse_date_column(series: pd.Series) -> pd.Series:
    """یک ستون تاریخ (که ممکن است شمسی یا میلادی باشد) را به datetime میلادی تبدیل می‌کند."""
    return series.apply(parse_date_value)
