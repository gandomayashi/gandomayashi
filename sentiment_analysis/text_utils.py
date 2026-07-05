"""Persian text normalization and cleaning utilities."""

import re
import unicodedata

ZWNJ = "‌"

_ARABIC_TO_PERSIAN = {
    "ي": "ی",
    "ك": "ک",
    "ۀ": "ه",
}

_DIACRITICS_PATTERN = re.compile(r"[ً-ٰٟۖ-ۭ]")

_ARABIC_INDIC_DIGITS = "٠١٢٣٤٥٦٧٨٩"
_PERSIAN_DIGITS = "۰۱۲۳۴۵۶۷۸۹"
_LATIN_DIGITS = "0123456789"
_DIGIT_MAP = str.maketrans(
    _ARABIC_INDIC_DIGITS + _PERSIAN_DIGITS,
    _LATIN_DIGITS + _LATIN_DIGITS,
)

_ZW_VARIANTS_PATTERN = re.compile(r"[​‍﻿]")
_MULTI_ZWNJ_PATTERN = re.compile(rf"{ZWNJ}+")
_WHITESPACE_PATTERN = re.compile(r"\s+")

_URL_PATTERN = re.compile(r"(https?://\S+|www\.\S+)")
_EMOJI_PATTERN = re.compile(
    "["
    "\U0001F300-\U0001FAFF"
    "\U00002600-\U000026FF"
    "\U00002700-\U000027BF"
    "\U0001F1E6-\U0001F1FF"
    "\U00002B00-\U00002BFF"
    "]+",
    flags=re.UNICODE,
)
# هر چیزی که حرف/رقم فارسی یا لاتین، فاصله یا نیم‌فاصله نباشد را علامت‌نگاری اضافی می‌دانیم
_EXTRA_PUNCT_PATTERN = re.compile(rf"[^\w\s{ZWNJ}]", flags=re.UNICODE)


def normalize_persian_text(text: str) -> str:
    """یکسان‌سازی حروف عربی/فارسی، حذف اعراب، یکسان‌سازی ارقام و نیم‌فاصله."""
    if not isinstance(text, str):
        return ""

    text = unicodedata.normalize("NFKC", text)

    for arabic_char, persian_char in _ARABIC_TO_PERSIAN.items():
        text = text.replace(arabic_char, persian_char)

    text = _DIACRITICS_PATTERN.sub("", text)
    text = text.translate(_DIGIT_MAP)

    text = _ZW_VARIANTS_PATTERN.sub(ZWNJ, text)
    text = _MULTI_ZWNJ_PATTERN.sub(ZWNJ, text)
    text = _WHITESPACE_PATTERN.sub(" ", text).strip()

    return text


def clean_text(text: str) -> str:
    """حذف لینک، ایموجی و علائم نگارشی اضافی (برای استفاده روی هر بند/جمله)."""
    if not isinstance(text, str):
        return ""

    text = _URL_PATTERN.sub(" ", text)
    text = _EMOJI_PATTERN.sub(" ", text)
    text = _EXTRA_PUNCT_PATTERN.sub(" ", text)
    text = _WHITESPACE_PATTERN.sub(" ", text).strip()

    return text
