"""استخراج دلایل موافقت/مخالفت، شروط، راهکار پیشنهادی و پیامدهای پیش‌بینی‌شده."""
from __future__ import annotations

from dataclasses import dataclass, field

from extraction.lexicons import (
    ADMIN_ONLY_MARKERS,
    CONDITIONAL_MARKERS,
    DECENTRALIZATION_MARKERS,
    REASON_KEYWORDS,
    STUDY_SUGGESTION_MARKERS,
)
from utils.logging_setup import get_logger

logger = get_logger("reason_extractor")

_RISK_CATEGORIES = {
    "خطر زلزله", "فرونشست زمین", "کمبود آب", "بحران زیست‌محیطی",
    "آسیب‌پذیری زیرساخت‌ها", "امنیت ملی", "پدافند غیرعامل",
    "پیامدهای اجتماعی", "پیامدهای اقتصادی",
}


@dataclass
class ExtractedReasons:
    supporting_reasons: list[str] = field(default_factory=list)
    opposing_reasons: list[str] = field(default_factory=list)
    conditions: list[str] = field(default_factory=list)
    mentioned_risks: list[str] = field(default_factory=list)
    proposed_solution: str = ""


def _matched_reason_categories(text: str) -> list[str]:
    return [
        category
        for category, keywords in REASON_KEYWORDS.items()
        if any(keyword in text for keyword in keywords)
    ]


def _extract_conditions(text: str) -> list[str]:
    conditions = []
    for marker in CONDITIONAL_MARKERS:
        idx = text.find(marker)
        if idx != -1:
            snippet = text[idx: idx + 120].strip()
            conditions.append(snippet)
    return conditions


def _proposed_solution(text: str) -> str:
    if any(marker in text for marker in ADMIN_ONLY_MARKERS):
        return "انتقال اداری/انتقال برخی وزارتخانه‌ها به‌جای انتقال کامل پایتخت"
    if any(marker in text for marker in DECENTRALIZATION_MARKERS):
        return "تمرکززدایی به‌جای انتقال کامل پایتخت"
    if any(marker in text for marker in STUDY_SUGGESTION_MARKERS):
        return "انجام مطالعات و بررسی بیشتر پیش از تصمیم‌گیری نهایی"
    return ""


def extract_reasons(context_text: str, viewpoint_category: str) -> ExtractedReasons:
    """دلایل، شروط، راهکار پیشنهادی و ریسک‌های ذکرشده را از متن پیرامونی دیدگاه استخراج می‌کند."""
    matched = _matched_reason_categories(context_text)
    result = ExtractedReasons()

    if "موافق" in viewpoint_category and "مخالف" not in viewpoint_category:
        result.supporting_reasons = matched
    elif "مخالف" in viewpoint_category:
        result.opposing_reasons = matched
    elif viewpoint_category in {
        "تأکید بر انتقال اداری، نه انتقال کامل",
        "تأکید بر تمرکززدایی بدون انتقال پایتخت",
    }:
        result.supporting_reasons = matched

    result.mentioned_risks = [c for c in matched if c in _RISK_CATEGORIES]
    result.conditions = _extract_conditions(context_text)
    result.proposed_solution = _proposed_solution(context_text)
    return result
