"""تشخیص و حذف رکوردهای تکراری (مقالات بازنشرشده و اظهارنظرهای تکراری).

استراتژی چندلایه:
1. یکسان بودن URL نرمال‌شده (شامل تشخیص نسخه چاپی/اصلی).
2. شباهت عنوان و متن با ``rapidfuzz`` (fuzzy matching).
3. در صورت وجود ``scikit-learn``، شباهت TF-IDF/cosine به‌عنوان تأییدیه اضافی.
4. برای اظهارنظرها: یکسان بودن نام فرد (نرمال‌شده) + شباهت بالای نقل‌قول مستقیم.

اطلاعات خام هرگز حذف نمی‌شوند؛ فقط یک رکورد به‌عنوان «اصلی» علامت‌گذاری شده و
بقیه در شیت ``Duplicates`` با دلیل تشخیص ثبت می‌شوند.
"""
from __future__ import annotations

from dataclasses import dataclass

from models import ArticleContent, Statement
from processing.normalizer import normalize_person_name, strip_print_marker
from utils.logging_setup import get_logger

logger = get_logger("deduplicator")

try:
    from rapidfuzz import fuzz

    _HAS_RAPIDFUZZ = True
except ImportError:  # pragma: no cover
    _HAS_RAPIDFUZZ = False

try:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity

    _HAS_SKLEARN = True
except ImportError:  # pragma: no cover
    _HAS_SKLEARN = False

TITLE_SIMILARITY_THRESHOLD = 88.0
TEXT_SIMILARITY_THRESHOLD = 85.0
QUOTE_SIMILARITY_THRESHOLD = 90.0


def _text_similarity_ratio(a: str, b: str) -> float:
    """شباهت دو متن را بین ۰ تا ۱۰۰ برمی‌گرداند."""
    if not a or not b:
        return 0.0
    if _HAS_RAPIDFUZZ:
        return fuzz.token_sort_ratio(a, b)
    # جایگزین ساده در نبود rapidfuzz: نسبت اشتراک کاراکترهای مشترک
    shorter, longer = sorted([a, b], key=len)
    if not longer:
        return 0.0
    common = sum(1 for ch in shorter if ch in longer)
    return 100.0 * common / max(len(longer), 1)


def _tfidf_similarity(a: str, b: str) -> float:
    """شباهت TF-IDF/cosine بین دو متن (۰ تا ۱۰۰) در صورت وجود scikit-learn."""
    if not _HAS_SKLEARN or not a or not b:
        return 0.0
    vectorizer = TfidfVectorizer()
    try:
        matrix = vectorizer.fit_transform([a, b])
    except ValueError:
        return 0.0
    similarity = cosine_similarity(matrix[0:1], matrix[1:2])[0][0]
    return float(similarity) * 100.0


@dataclass
class DuplicateRecord:
    duplicate_url: str
    original_url: str
    reason: str
    similarity_score: float
    record_type: str  # "article" | "statement"


def deduplicate_articles(
    articles: list[ArticleContent],
) -> tuple[list[ArticleContent], list[DuplicateRecord]]:
    """مقالات تکراری/بازنشرشده را شناسایی می‌کند.

    خروجی: (فهرست مقالات نگه‌داشته‌شده به‌عنوان منبع اصلی، فهرست رکوردهای تکراری)
    """
    kept: list[ArticleContent] = []
    duplicates: list[DuplicateRecord] = []
    seen_stripped_urls: dict[str, ArticleContent] = {}

    for article in articles:
        stripped = strip_print_marker(article.normalized_url)

        # لایه ۱: یکسان بودن URL نرمال‌شده (یا فقط تفاوت نسخه چاپی)
        if stripped in seen_stripped_urls:
            original = seen_stripped_urls[stripped]
            article.is_duplicate = True
            article.duplicate_of = original.article_id
            duplicates.append(
                DuplicateRecord(
                    duplicate_url=article.source_url,
                    original_url=original.source_url,
                    reason="URL یکسان یا نسخه چاپی همان مطلب",
                    similarity_score=100.0,
                    record_type="article",
                )
            )
            continue

        # لایه ۲: شباهت عنوان و متن با مقالات قبلاً نگه‌داشته‌شده
        matched_original = None
        best_score = 0.0
        best_reason = ""
        for existing in kept:
            if existing.domain == article.domain:
                continue  # بازنشر در همان دامنه بعید است؛ تمرکز روی رسانه‌های مختلف
            title_score = _text_similarity_ratio(article.title, existing.title)
            if title_score < TITLE_SIMILARITY_THRESHOLD:
                continue
            text_score = _text_similarity_ratio(
                article.cleaned_text[:2000], existing.cleaned_text[:2000]
            )
            tfidf_score = _tfidf_similarity(article.cleaned_text, existing.cleaned_text)
            combined_score = max(text_score, tfidf_score)
            if combined_score >= TEXT_SIMILARITY_THRESHOLD and combined_score > best_score:
                best_score = combined_score
                matched_original = existing
                best_reason = f"شباهت عنوان ({title_score:.0f}) و متن ({combined_score:.0f})"

        if matched_original is not None:
            article.is_duplicate = True
            article.duplicate_of = matched_original.article_id
            matched_original.republished_urls = getattr(matched_original, "republished_urls", [])
            duplicates.append(
                DuplicateRecord(
                    duplicate_url=article.source_url,
                    original_url=matched_original.source_url,
                    reason=best_reason,
                    similarity_score=best_score,
                    record_type="article",
                )
            )
            continue

        seen_stripped_urls[stripped] = article
        kept.append(article)

    logger.info(
        "حذف تکرار مقالات: %d مقاله ورودی، %d مقاله منحصربه‌فرد، %d مورد تکراری.",
        len(articles), len(kept), len(duplicates),
    )
    return kept, duplicates


def deduplicate_statements(
    statements: list[Statement],
) -> tuple[list[Statement], list[DuplicateRecord]]:
    """اظهارنظرهای تکراری (همان فرد + نقل‌قول مشابه از مقالات بازنشرشده) را ادغام می‌کند."""
    kept: list[Statement] = []
    duplicates: list[DuplicateRecord] = []

    for statement in statements:
        person_key, _ = normalize_person_name(statement.person_mention.person_name)
        matched = None

        for existing in kept:
            existing_key, _ = normalize_person_name(existing.person_mention.person_name)
            if person_key != existing_key or not person_key:
                continue
            quote_score = _text_similarity_ratio(
                statement.direct_quote, existing.direct_quote
            )
            if quote_score >= QUOTE_SIMILARITY_THRESHOLD:
                matched = existing
                break
            # حتی بدون نقل‌قول، اگر خلاصه دیدگاه بسیار مشابه و مقاله تکراری علامت خورده
            if statement.article.is_duplicate and statement.article.duplicate_of == existing.article.article_id:
                matched = existing
                break

        if matched is not None:
            if statement.article.source_url not in matched.republished_urls:
                matched.republished_urls.append(statement.article.source_url)
            duplicates.append(
                DuplicateRecord(
                    duplicate_url=statement.article.source_url,
                    original_url=matched.article.source_url,
                    reason="همان فرد و نقل‌قول مشابه (احتمالاً بازنشر خبر)",
                    similarity_score=100.0,
                    record_type="statement",
                )
            )
            continue

        kept.append(statement)

    logger.info(
        "حذف تکرار اظهارنظرها: %d ورودی، %d منحصربه‌فرد، %d تکراری.",
        len(statements), len(kept), len(duplicates),
    )
    return kept, duplicates
