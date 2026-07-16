"""استخراج مکان/شهر پیشنهادی برای پایتخت جدید از متن دیدگاه یک فرد."""
from __future__ import annotations

from extraction.lexicons import PROPOSED_LOCATION_CANDIDATES
from utils.logging_setup import get_logger

logger = get_logger("location_extractor")


def extract_proposed_location(context_text: str, fallback_text: str = "") -> str:
    """نام شهر/منطقه پیشنهادی را در متن پیرامونی جستجو می‌کند؛ در صورت نبود، در کل متن مقاله."""
    for location in PROPOSED_LOCATION_CANDIDATES:
        if location in context_text:
            return location
    if fallback_text:
        for location in PROPOSED_LOCATION_CANDIDATES:
            if location in fallback_text:
                return location
    return ""
