"""طبقه‌بندی دیدگاه هر فرد درباره انتقال پایتخت.

طبقه‌بندی صرفاً بر پایه وجود یک کلمه مانند «موافق» یا «مخالف» انجام نمی‌شود؛
ترکیبی از نشانگرهای شرطی، تمرکززدایی، انتقال اداری، و عبارات موافقت/مخالفت
(شامل جملات منفی مانند «امکان‌پذیر نیست») بررسی می‌شود. ترتیب بررسی از
خاص‌ترین به عمومی‌ترین طبقه است تا مواردی مانند «انتقال وزارتخانه‌ها مفید
است اما انتقال کامل ضروری نیست» درست دسته‌بندی شوند.
"""
from __future__ import annotations

from dataclasses import dataclass

from extraction.lexicons import (
    CONDITIONAL_MARKERS,
    DECENTRALIZATION_MARKERS,
    OPPOSE_KEYWORDS,
    STUDY_SUGGESTION_MARKERS,
    SUPPORT_KEYWORDS,
)
from utils.logging_setup import get_logger

logger = get_logger("viewpoint_extractor")

_ADMIN_MENTION_WORDS = ["وزارتخانه", "ادارات", "انتقال اداری"]
_FULL_TRANSFER_NEGATION_WORDS = ["ضروری نیست", "لازم نیست", "نیست", "نباید", "کافی نیست"]
_TOPIC_WORDS = ["پایتخت", "انتقال"]


@dataclass
class ViewpointClassification:
    category: str
    confidence: float
    evidence: str


def classify_viewpoint(context_text: str) -> ViewpointClassification:
    """متن پیرامونی یک اظهارنظر را به یکی از طبقات دیدگاه نگاشت می‌کند."""
    text = context_text or ""

    has_admin_mention = any(word in text for word in _ADMIN_MENTION_WORDS)
    has_full_transfer_phrase = "انتقال کامل" in text
    has_full_negation = any(neg in text for neg in _FULL_TRANSFER_NEGATION_WORDS)
    if has_admin_mention and (
        (has_full_transfer_phrase and has_full_negation)
        or "بدون انتقال کامل" in text
        or "نه انتقال کامل" in text
    ):
        return ViewpointClassification(
            "تأکید بر انتقال اداری، نه انتقال کامل", 0.7,
            "اشاره به انتقال وزارتخانه/ادارات همراه با نفی انتقال کامل پایتخت",
        )

    if any(marker in text for marker in DECENTRALIZATION_MARKERS):
        return ViewpointClassification(
            "تأکید بر تمرکززدایی بدون انتقال پایتخت", 0.75,
            "اشاره صریح به تمرکززدایی به‌جای انتقال پایتخت",
        )

    has_condition = any(marker in text for marker in CONDITIONAL_MARKERS)
    has_support = any(keyword in text for keyword in SUPPORT_KEYWORDS)
    has_oppose = any(keyword in text for keyword in OPPOSE_KEYWORDS)

    if has_condition and has_oppose:
        return ViewpointClassification(
            "مخالف مشروط", 0.7, "وجود شرط همراه با عبارت مخالفت/نفی امکان‌پذیری",
        )
    if has_condition and has_support:
        return ViewpointClassification(
            "موافق مشروط", 0.7, "وجود شرط همراه با عبارت موافقت",
        )

    if any(marker in text for marker in STUDY_SUGGESTION_MARKERS):
        return ViewpointClassification(
            "پیشنهاد بررسی و مطالعه بیشتر", 0.6, "پیشنهاد انجام مطالعات/بررسی بیشتر",
        )

    if has_condition and not has_support and not has_oppose:
        return ViewpointClassification(
            "پیشنهاد بررسی و مطالعه بیشتر", 0.45, "وجود شرط بدون موضع صریح موافق/مخالف",
        )

    if has_oppose:
        return ViewpointClassification("مخالف انتقال پایتخت", 0.75, "وجود عبارات مخالفت/نفی امکان‌پذیری")

    if has_support:
        return ViewpointClassification("موافق انتقال پایتخت", 0.7, "وجود عبارات موافقت/ضرورت انتقال")

    if any(word in text for word in _TOPIC_WORDS):
        return ViewpointClassification("خنثی یا صرفاً توصیفی", 0.4, "ذکر موضوع بدون موضع‌گیری مشخص")

    return ViewpointClassification("نامشخص", 0.0, "هیچ نشانه‌ای از موضع یافت نشد")


def summarize_viewpoint(context_text: str, max_length: int = 220) -> str:
    """خلاصه‌ای کوتاه (یک یا دو جمله) از دیدگاه بر پایه متن پیرامونی می‌سازد."""
    text = (context_text or "").strip()
    if len(text) <= max_length:
        return text
    truncated = text[:max_length]
    last_space = truncated.rfind(" ")
    if last_space > 0:
        truncated = truncated[:last_space]
    return truncated.strip() + "…"
