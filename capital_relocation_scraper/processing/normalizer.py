"""نرمال‌سازی URL و نام اشخاص فارسی.

نرمال‌سازی صحیح، پیش‌نیاز تشخیص درست موارد تکراری (URL یا نام یک شخص) است.
"""
from __future__ import annotations

import re
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

# پارامترهای ردیابی/تبلیغاتی که باید از URL حذف شوند
_TRACKING_PARAMS = {
    "utm_source", "utm_medium", "utm_campaign", "utm_term", "utm_content",
    "utm_id", "fbclid", "gclid", "yclid", "mc_cid", "mc_eid", "ref", "ref_src",
    "spm", "_ga", "amp",
}

# الگوهایی که معمولاً نسخه چاپی یک مطلب را نشان می‌دهند
_PRINT_URL_PATTERNS = [
    re.compile(r"/print/"),
    re.compile(r"[?&]print=1"),
    re.compile(r"/print-version/"),
    re.compile(r"tprint"),
]

# پیشوندها و عناوینی که باید از نام شخص جدا شوند (اما به‌عنوان title_prefix ثبت می‌شوند)
PERSON_TITLE_PREFIXES = [
    "دکتر", "مهندس", "حجت‌الاسلام", "حجت الاسلام", "آیت‌الله", "آیت الله",
    "استاد", "پروفسور", "سردار", "سرلشکر", "سرتیپ",
]


def normalize_url(url: str) -> str:
    """URL را برای تشخیص تکراری‌ها نرمال‌سازی می‌کند.

    عملیات انجام‌شده:
    * یکسان‌سازی http/https (همیشه https در خروجی نرمال‌شده).
    * حذف پارامترهای ردیابی/تبلیغاتی (UTM و مشابه).
    * حذف fragment (#...).
    * حذف اسلش اضافی انتهای مسیر.
    * حذف www. از ابتدای دامنه.
    * مرتب‌سازی الفبایی پارامترهای باقی‌مانده برای مقایسه پایدار.
    """
    if not url:
        return ""

    url = url.strip()
    if not url.startswith(("http://", "https://")):
        url = "https://" + url

    parsed = urlparse(url)
    scheme = "https"
    netloc = parsed.netloc.lower()
    if netloc.startswith("www."):
        netloc = netloc[4:]

    path = parsed.path.rstrip("/") or ""

    query_pairs = [
        (k, v) for k, v in parse_qsl(parsed.query, keep_blank_values=True)
        if k.lower() not in _TRACKING_PARAMS
    ]
    query_pairs.sort(key=lambda kv: kv[0])
    query = urlencode(query_pairs)

    normalized = urlunparse((scheme, netloc, path, "", query, ""))
    return normalized


def is_print_version_url(url: str) -> bool:
    """آیا این URL به نسخه چاپی یک مطلب اشاره دارد؟"""
    return any(pattern.search(url) for pattern in _PRINT_URL_PATTERNS)


def strip_print_marker(normalized_url: str) -> str:
    """برای تشخیص نسخه چاپی و اصلی یکسان، نشانگرهای print را از URL حذف می‌کند."""
    result = normalized_url
    for pattern in _PRINT_URL_PATTERNS:
        result = pattern.sub("/", result)
    return result.rstrip("/")


_ARABIC_TO_PERSIAN_CHARS = str.maketrans({
    "ي": "ی",
    "ك": "ک",
    "ة": "ه",
    "ۀ": "ه",
    "‌": " ",  # نیم‌فاصله به فاصله معمولی برای مقایسه یکسان
})


def _clean_arabic_chars(text: str) -> str:
    return text.translate(_ARABIC_TO_PERSIAN_CHARS)


def normalize_person_name(raw_name: str) -> tuple[str, str]:
    """نام خام فرد را نرمال‌سازی کرده و پیشوند عنوان را جدا می‌کند.

    خروجی: (نام نرمال‌شده بدون پیشوند، پیشوند عنوان در صورت وجود)
    """
    if not raw_name:
        return "", ""

    name = raw_name.strip()
    name = _clean_arabic_chars(name)
    name = re.sub(r"\s+", " ", name).strip(" .،,")

    title_prefix = ""
    for prefix in sorted(PERSON_TITLE_PREFIXES, key=len, reverse=True):
        prefix_clean = _clean_arabic_chars(prefix)
        if name.startswith(prefix_clean + " "):
            title_prefix = prefix
            name = name[len(prefix_clean):].strip()
            break

    # حذف پسوندهایی مثل «آقای»، «خانم» که گاهی همراه نام می‌آیند
    name = re.sub(r"^(آقای|خانم)\s+", "", name)

    normalized = name.lower()
    normalized = re.sub(r"[^\w\s؀-ۿ]", "", normalized)
    normalized = re.sub(r"\s+", " ", normalized).strip()

    return normalized, title_prefix


def normalize_whitespace(text: str) -> str:
    """فاصله‌ها، نیم‌فاصله‌ها و خطوط خالی اضافی را یکسان‌سازی می‌کند."""
    if not text:
        return ""
    text = text.replace("‌", "‌")  # نیم‌فاصله حفظ می‌شود
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()
