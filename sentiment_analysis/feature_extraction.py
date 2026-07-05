"""Clause segmentation, aspect (feature) extraction and lexicon-based sentiment scoring."""

import re

from config import airline_features, positive_words, negative_words, negation_words

# جملات/نظرات را روی علائم پایانی و حروف ربط تقابلی (اما/ولی/...) می‌شکنیم تا
# احساس هر بخش جداگانه سنجیده شود. «و» عمداً جزو جداکننده‌ها نیست چون اغلب
# داخل یک عبارت (مثل «غذا و نوشیدنی») به کار می‌رود، نه بین دو جمله‌ی متضاد.
_CONTRAST_CONJUNCTIONS = ["اما", "ولی", "لیکن", "با این حال", "هرچند", "در حالی که"]
_CLAUSE_BOUNDARY_PATTERN = re.compile(
    r"[.!؟?؛]+|،|\b(?:" + "|".join(_CONTRAST_CONJUNCTIONS) + r")\b"
)


def split_into_clauses(text: str) -> list[str]:
    """متن را به بندهای کوچک‌تر برای تحلیل احساسِ مستقل هر بخش می‌شکند."""
    if not text:
        return []
    parts = _CLAUSE_BOUNDARY_PATTERN.split(text)
    return [p.strip() for p in parts if p and p.strip()]


def extract_features(clause_text: str) -> list[tuple[str, str]]:
    """برای یک بند از متن، ویژگی‌های خدمات ایرلاین مطرح‌شده در آن را برمی‌گرداند.

    خروجی لیستی از (feature, matched_keyword) است؛ برای هر ویژگی حداکثر یک بار
    (اولین کلیدواژه‌ی منطبق) در هر بند گزارش می‌شود.
    """
    matches = []
    for feature, keywords in airline_features.items():
        for keyword in keywords:
            if keyword in clause_text:
                matches.append((feature, keyword))
                break
    return matches


def _is_negated_after(text: str, end_idx: int, window: int = 15) -> bool:
    """بررسی می‌کند که آیا بلافاصله بعد از یک واژه‌ی احساسی، عبارت نافی آمده است.

    مثال: «خوب نبود» -> نفی شده ، «بد نبود» -> نفی شده
    """
    following = text[end_idx:end_idx + window].split()
    for token in following[:2]:
        stripped = token.strip(".,!؟،؛")
        if stripped in negation_words:
            return True
    return False


def detect_sentiment_for_feature(clause_text: str, feature: str | None = None) -> tuple[str, float, float]:
    """امتیاز مثبت/منفی یک بند را با روش Lexicon-Based محاسبه و برچسب نهایی را برمی‌گرداند.

    پارامتر ``feature`` فعلاً در محاسبه دخالتی ندارد، اما نگه داشته شده تا در
    آینده بتوان واژه‌نامه‌ی احساسات مخصوص هر ویژگی (مثلاً واژگان خاص «تاخیر»)
    را بدون تغییر امضای تابع اضافه کرد.
    """
    positive_score = 0.0
    negative_score = 0.0

    for word in positive_words:
        for match in re.finditer(re.escape(word), clause_text):
            if _is_negated_after(clause_text, match.end()):
                negative_score += 1
            else:
                positive_score += 1

    for word in negative_words:
        for match in re.finditer(re.escape(word), clause_text):
            if _is_negated_after(clause_text, match.end()):
                # «بد نبود» یعنی نظر منفی خنثی/تلطیف‌شده است، نه واقعاً منفی
                positive_score += 0.5
            else:
                negative_score += 1

    if positive_score > negative_score:
        sentiment = "positive"
    elif negative_score > positive_score:
        sentiment = "negative"
    else:
        sentiment = "neutral"

    return sentiment, positive_score, negative_score
