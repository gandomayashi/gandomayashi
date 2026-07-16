"""تشخیص نقل‌قول مستقیم/غیرمستقیم و نوع اظهارنظر برای هر فرد.

نقل‌قول مستقیم فقط زمانی پذیرفته می‌شود که عیناً بین گیومه («»، "" یا '') در
متن مقاله یافت شود؛ این کار برای اعتبارسنجی بعدی (``processing/validator.py``)
ضروری است چون نقل‌قولی که در متن منبع وجود نداشته باشد نباید پذیرفته شود.
"""
from __future__ import annotations

import re

from extraction.lexicons import INTRODUCTION_VERBS
from models import ArticleContent, PersonMention
from utils.logging_setup import get_logger

logger = get_logger("quote_extractor")

_QUOTE_PATTERN = re.compile(r"[«\"“]([^»\"”]{10,600})[»\"”]")
_RE_QUOTE_MARKERS = ["به نقل از", "به گزارش", "نقل کرد از"]
_INDIRECT_MARKERS = ["گفت که", "اظهار داشت که", "بیان کرد که", "تصریح کرد که"]

WINDOW_BEFORE = 60
WINDOW_AFTER = 500


def _get_context_window(full_text: str, sentence: str) -> tuple[str, int]:
    idx = full_text.find(sentence)
    if idx == -1:
        return sentence, 0
    start = max(0, idx - WINDOW_BEFORE)
    end = min(len(full_text), idx + len(sentence) + WINDOW_AFTER)
    return full_text[start:end], idx


def extract_quote_for_person(
    person: PersonMention, article: ArticleContent
) -> tuple[str, str, str, float]:
    """برای یک فرد، نقل‌قول مستقیم (در صورت وجود)، متن پیرامونی، نوع اظهارنظر و اطمینان را برمی‌گرداند."""
    sentence = person.introduction_sentence
    window, _ = _get_context_window(article.cleaned_text, sentence)

    quote_match = _QUOTE_PATTERN.search(window)
    if quote_match:
        direct_quote = quote_match.group(1).strip()
        # اطمینان از این‌که نقل‌قول واقعاً در متن اصلی (نه فقط پنجره) وجود دارد
        if direct_quote in article.cleaned_text:
            return direct_quote, window.strip(), "نقل‌قول مستقیم", 0.8

    if any(marker in window for marker in _RE_QUOTE_MARKERS):
        return "", window.strip(), "نقل‌قول یک رسانه از رسانه دیگر", 0.5

    if any(marker in window for marker in _INDIRECT_MARKERS):
        return "", window.strip(), "نقل‌قول غیرمستقیم", 0.55

    if any(verb in sentence for verb in INTRODUCTION_VERBS):
        return "", window.strip(), "بازنویسی خبرنگار", 0.45

    return "", window.strip(), "بدون انتساب روشن", 0.3
