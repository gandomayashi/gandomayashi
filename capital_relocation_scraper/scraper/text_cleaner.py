"""پاک‌سازی متن فارسی استخراج‌شده از صفحات وب.

وظایف این ماژول:
* یکسان‌سازی حروف عربی/فارسی (ي→ی، ك→ک).
* یکسان‌سازی اعداد فارسی/عربی به لاتین در صورت نیاز برای تاریخ‌ها.
* حذف خطوط تکراری/بی‌ربط رایج (کپشن، اشتراک خبرنامه، دنبال کردن ما در...).
* تشخیص اینکه آیا متن غالباً فارسی است یا خیر.
"""
from __future__ import annotations

import re

_ARABIC_TO_PERSIAN = str.maketrans({
    "ي": "ی",
    "ك": "ک",
    "ة": "ه",
    "ۀ": "ه",
    "ٱ": "ا",
    "إ": "ا",
    "أ": "ا",
})

_ARABIC_DIGITS_TO_LATIN = str.maketrans({
    "٠": "0", "١": "1", "٢": "2", "٣": "3", "٤": "4",
    "٥": "5", "٦": "6", "٧": "7", "٨": "8", "٩": "9",
    "۰": "0", "۱": "1", "۲": "2", "۳": "3", "۴": "4",
    "۵": "5", "۶": "6", "۷": "7", "۸": "8", "۹": "9",
})

# خطوط/جملات تکراری رایج در سایت‌های خبری که باید حذف شوند
_BOILERPLATE_PATTERNS = [
    re.compile(r"^\s*(اشتراک‌گذاری|کپی شد|چاپ|ارسال به دوستان)\s*$"),
    re.compile(r"^\s*(دنبال کردن ما در|عضویت در کانال|کانال تلگرام)\b.*$"),
    re.compile(r"^\s*(نظر شما|ثبت نظر|ارسال نظر)\s*:?\s*$"),
    re.compile(r"^\s*کلیه حقوق.*محفوظ است\.?\s*$"),
    re.compile(r"^\s*انتهای پیام\s*/?\s*$"),
    re.compile(r"^\s*کد خبر\s*[:：]?\s*\d*\s*$"),
]

_PERSIAN_CHAR_RE = re.compile(r"[؀-ۿ]")


def normalize_persian_chars(text: str) -> str:
    """حروف عربی رایج را به معادل فارسی استاندارد تبدیل می‌کند."""
    return text.translate(_ARABIC_TO_PERSIAN) if text else ""


def normalize_digits_to_latin(text: str) -> str:
    """ارقام فارسی/عربی را به ارقام لاتین تبدیل می‌کند (برای پردازش تاریخ)."""
    return text.translate(_ARABIC_DIGITS_TO_LATIN) if text else ""


def remove_boilerplate_lines(text: str) -> str:
    """خطوط تکراری/بی‌ربط رایج سایت‌های خبری (اشتراک‌گذاری، کپی‌رایت و...) را حذف می‌کند."""
    if not text:
        return ""
    lines = text.splitlines()
    cleaned_lines = []
    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue
        if any(pattern.match(stripped) for pattern in _BOILERPLATE_PATTERNS):
            continue
        cleaned_lines.append(line)
    return "\n".join(cleaned_lines)


def clean_article_text(raw_text: str) -> str:
    """محتوای اصلی مقاله را پاک‌سازی می‌کند: نرمال‌سازی حروف، حذف boilerplate و فاصله‌های اضافی."""
    if not raw_text:
        return ""
    text = normalize_persian_chars(raw_text)
    text = remove_boilerplate_lines(text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def is_mostly_persian(text: str, threshold: float = 0.3) -> bool:
    """بررسی می‌کند آیا نسبت کاراکترهای فارسی/عربی در متن بالاتر از آستانه است.

    برای فیلتر کردن صفحاتی که به‌اشتباه با محتوای غیرفارسی (مثلاً فقط انگلیسی)
    استخراج شده‌اند استفاده می‌شود.
    """
    if not text:
        return False
    letters = [ch for ch in text if ch.isalpha()]
    if not letters:
        return False
    persian_count = sum(1 for ch in letters if _PERSIAN_CHAR_RE.match(ch))
    return (persian_count / len(letters)) >= threshold
