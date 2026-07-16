"""تبدیل تاریخ شمسی و میلادی.

از کتابخانه ``jdatetime`` استفاده می‌شود. در صورت نبود این کتابخانه، توابع
مقدار خالی برمی‌گردانند تا بقیه برنامه بدون خطا اجرا شود.
"""
from __future__ import annotations

import re
from datetime import date, datetime
from typing import Optional

try:
    import jdatetime

    _HAS_JDATETIME = True
except ImportError:  # pragma: no cover
    _HAS_JDATETIME = False

_JALALI_DATE_RE = re.compile(r"(1[34]\d{2})[/\-](\d{1,2})[/\-](\d{1,2})")
_GREGORIAN_DATE_RE = re.compile(r"(19|20)\d{2}[/\-](\d{1,2})[/\-](\d{1,2})")


def gregorian_to_jalali(g_date: date) -> str:
    """تاریخ میلادی را به رشته تاریخ شمسی (YYYY-MM-DD) تبدیل می‌کند."""
    if not _HAS_JDATETIME:
        return ""
    j = jdatetime.date.fromgregorian(date=g_date)
    return j.strftime("%Y-%m-%d")


def jalali_to_gregorian(year: int, month: int, day: int) -> Optional[date]:
    """تاریخ شمسی را به تاریخ میلادی تبدیل می‌کند."""
    if not _HAS_JDATETIME:
        return None
    try:
        j = jdatetime.date(year, month, day)
        return j.togregorian()
    except ValueError:
        return None


def parse_any_date(text: str) -> tuple[Optional[str], Optional[str]]:
    """رشته تاریخ (شمسی یا میلادی) را تشخیص داده و هر دو معادل را برمی‌گرداند.

    خروجی: (تاریخ میلادی ISO، تاریخ شمسی) — هرکدام که قابل تشخیص نبود، None است.
    """
    if not text:
        return None, None

    jalali_match = _JALALI_DATE_RE.search(text)
    if jalali_match:
        year, month, day = (int(x) for x in jalali_match.groups())
        gregorian = jalali_to_gregorian(year, month, day)
        jalali_str = f"{year:04d}-{month:02d}-{day:02d}"
        gregorian_str = gregorian.isoformat() if gregorian else None
        return gregorian_str, jalali_str

    gregorian_match = _GREGORIAN_DATE_RE.search(text)
    if gregorian_match:
        try:
            parsed = datetime.fromisoformat(text[:10])
            gregorian_str = parsed.date().isoformat()
            jalali_str = gregorian_to_jalali(parsed.date()) or None
            return gregorian_str, jalali_str
        except ValueError:
            return None, None

    return None, None


def year_in_range(
    gregorian_iso: Optional[str],
    jalali_str: Optional[str],
    start_year: Optional[int],
    end_year: Optional[int],
    calendar: str = "jalali",
) -> bool:
    """بررسی می‌کند آیا تاریخ داده‌شده در بازه سال درخواستی (شمسی یا میلادی) قرار دارد."""
    if start_year is None and end_year is None:
        return True

    target: Optional[str] = jalali_str if calendar == "jalali" else gregorian_iso
    if not target:
        return True  # اگر تاریخ نامشخص است، رکورد فیلتر نمی‌شود (برای جلوگیری از حذف نادرست)

    try:
        year = int(target[:4])
    except ValueError:
        return True

    if start_year is not None and year < start_year:
        return False
    if end_year is not None and year > end_year:
        return False
    return True
