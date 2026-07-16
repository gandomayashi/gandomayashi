"""شناسایی افرادی که درباره انتقال پایتخت اظهارنظر کرده‌اند.

روش: ترکیبی از الگوهای متنی/عبارات منظم بر پایه افعال معرفی گوینده
(«گفت»، «اظهار کرد»، ...)، عبارات پیشوندی («به گفته»، «از نظر»)، و الگوهای
سمت/عنوان کنار نام («[نام]، نماینده مجلس»). در صورت نصب بودن ``hazm``، از
لیست ریشه‌ای/ توکنایزر آن برای پالایش بهتر مرزهای جمله استفاده می‌شود.

اسامی سازمان‌ها، رسانه‌ها و شهرها با فهرست ``lexicons.STOPWORDS_FOR_NAME``
پالایش می‌شوند تا به‌اشتباه به‌عنوان نام شخص ثبت نشوند.
"""
from __future__ import annotations

import re

from extraction.lexicons import (
    ALL_POSITION_PHRASES,
    FUNCTION_WORD_TOKENS,
    INTRODUCTION_VERBS,
    POSITION_KEYWORDS,
    PRE_NAME_INTRO_PHRASES,
    STOPWORDS_FOR_NAME,
    TITLE_PREFIX_WORDS,
)
from models import ArticleContent, PersonMention
from processing.normalizer import normalize_person_name
from utils.logging_setup import get_logger

logger = get_logger("person_extractor")

try:
    from hazm import SentenceTokenizer

    _sentence_tokenizer = SentenceTokenizer()
    _HAS_HAZM = True
except ImportError:  # pragma: no cover
    _sentence_tokenizer = None
    _HAS_HAZM = False

NAME_TOKEN = r"[؀-ۿ‌]+"
NAME_CANDIDATE = rf"({NAME_TOKEN}(?:\s+{NAME_TOKEN}){{1,3}})"


def _escape_join(phrases: list[str]) -> str:
    return "|".join(re.escape(p) for p in sorted(phrases, key=len, reverse=True))


_VERB_PATTERN = re.compile(
    NAME_CANDIDATE + r"\s+(?:" + _escape_join(INTRODUCTION_VERBS) + r")\b"
)
_INTRO_PHRASE_PATTERN = re.compile(
    r"(?:" + _escape_join(PRE_NAME_INTRO_PHRASES) + r")\s+" + NAME_CANDIDATE
)
_TITLE_AFTER_PATTERN = re.compile(
    NAME_CANDIDATE + r"\s*[,،]\s*(?:" + _escape_join(ALL_POSITION_PHRASES) + r")"
)
_TITLE_BEFORE_PATTERN = re.compile(
    r"(?:" + _escape_join(ALL_POSITION_PHRASES) + r")\s+" + NAME_CANDIDATE
)

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!؟])\s+|\n+")


def _split_sentences(text: str) -> list[str]:
    if _HAS_HAZM and _sentence_tokenizer is not None:
        try:
            return _sentence_tokenizer.tokenize(text)
        except Exception:  # noqa: BLE001
            pass
    return [s.strip() for s in _SENTENCE_SPLIT_RE.split(text) if s.strip()]


def _contains_stopword(candidate: str) -> bool:
    return any(stopword in candidate for stopword in STOPWORDS_FOR_NAME)


def _looks_like_person_name(candidate: str) -> bool:
    tokens = candidate.split()
    if not (2 <= len(tokens) <= 4):
        return False
    if any(len(tok) < 2 for tok in tokens):
        return False
    if _contains_stopword(candidate):
        return False
    if any(tok in FUNCTION_WORD_TOKENS for tok in tokens):
        return False
    return True


def _find_position_in_sentence(sentence: str) -> tuple[str, str]:
    """سمت فرد را در همان جمله جستجو می‌کند. خروجی: (دسته سمت، عبارت یافت‌شده)."""
    for category, phrases in POSITION_KEYWORDS.items():
        for phrase in phrases:
            if phrase in sentence:
                return category, phrase
    return "", ""


def _has_title_prefix(candidate: str) -> bool:
    return any(candidate.startswith(prefix) for prefix in TITLE_PREFIX_WORDS)


def extract_persons(article: ArticleContent) -> list[PersonMention]:
    """افراد اظهارنظرکننده را از عنوان و متن مقاله استخراج می‌کند.

    برای هر فرد یک PersonMention با نام، پیشوند عنوان، سمت (در صورت یافتن)،
    جمله معرفی و سطح اطمینان تشخیص برگردانده می‌شود. تکرارهای هم‌نام در یک
    مقاله ادغام و بهترین اطمینان/سمت نگه داشته می‌شود.
    """
    text_blocks = [article.title] + _split_sentences(article.cleaned_text)
    found: dict[str, PersonMention] = {}

    pattern_confidence = [
        (_TITLE_AFTER_PATTERN, 0.8),
        (_TITLE_BEFORE_PATTERN, 0.8),
        (_INTRO_PHRASE_PATTERN, 0.65),
        (_VERB_PATTERN, 0.6),
    ]

    for sentence in text_blocks:
        if not sentence or "پایتخت" not in sentence and "انتقال" not in sentence:
            # فقط جملاتی که به موضوع انتقال پایتخت مرتبط‌اند در نظر گرفته می‌شوند
            # مگر این‌که جمله بسیار کوتاه (مثلا عنوان) باشد که همیشه بررسی می‌شود
            if sentence != article.title:
                continue

        for pattern, base_confidence in pattern_confidence:
            for match in pattern.finditer(sentence):
                raw_candidate = match.group(1).strip()
                if not _looks_like_person_name(raw_candidate):
                    continue

                normalized_name, title_prefix = normalize_person_name(raw_candidate)
                if not normalized_name:
                    continue

                confidence = base_confidence
                if title_prefix or _has_title_prefix(raw_candidate):
                    confidence = min(confidence + 0.15, 0.97)

                position_category, position_phrase = _find_position_in_sentence(sentence)
                if position_category:
                    confidence = min(confidence + 0.1, 0.97)

                existing = found.get(normalized_name)
                if existing is None or confidence > existing.person_confidence:
                    found[normalized_name] = PersonMention(
                        person_name=raw_candidate,
                        normalized_person_name=normalized_name,
                        article_id=article.article_id,
                        source_url=article.source_url,
                        title_prefix=title_prefix,
                        position=position_category,
                        introduction_sentence=sentence.strip(),
                        person_confidence=round(confidence, 2),
                    )
                elif existing is not None and not existing.position and position_category:
                    existing.position = position_category
                    existing.introduction_sentence = existing.introduction_sentence or sentence.strip()

    persons = list(found.values())
    logger.info("استخراج اشخاص: %d نفر در مقاله %s شناسایی شدند.", len(persons), article.article_id)
    return persons
