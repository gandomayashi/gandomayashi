"""Aspect (service feature) detection in review text.

Rules enforced here (per the project spec):
- multi-word phrases are matched before single words, longest first, so
  "on time" is never broken into the standalone word "time".
- all matching is whole-token (via \\b or explicit tokenization), so "late"
  never matches inside "later" or "delegate".
- single-word keywords are matched via Porter-stem comparison so
  delay/delays/delayed/delaying (and similarly cancel/cancelled/canceled/
  cancellation) all map to the same concept without having to be listed
  individually in airline_aspects.yaml.
"""

from __future__ import annotations

import re

from nltk.stem import PorterStemmer

from src.config import CONTRAST_WORDS, get_airline_aspects, setup_logging

logger = setup_logging()
_stemmer = PorterStemmer()

_TOKEN_PATTERN = re.compile(r"[a-z']+")


def _build_phrase_pattern(phrases: list[str]) -> re.Pattern | None:
    if not phrases:
        return None
    escaped = sorted((re.escape(p) for p in phrases), key=len, reverse=True)
    return re.compile(r"\b(" + "|".join(escaped) + r")\b", flags=re.IGNORECASE)


def compile_term_list(terms: list[str]) -> dict:
    """یک لیست عبارت (تک‌کلمه یا چندکلمه) را برای تطبیق سریع کامپایل می‌کند."""
    normalized = sorted({t.lower().strip() for t in terms if t and t.strip()}, key=len, reverse=True)
    multi_word = [t for t in normalized if " " in t or "-" in t]
    single_word = [t for t in normalized if t not in multi_word]

    return {
        "phrase_pattern": _build_phrase_pattern(multi_word),
        "single_word_stems": {_stemmer.stem(w): w for w in single_word},
    }


def _tokenize_and_stem(text_lower: str) -> dict[str, str]:
    """متن را توکنایز می‌کند و هر توکن را به stem آن نگاشت می‌کند (برای تطبیق شکل‌های صرفی)."""
    stems: dict[str, str] = {}
    for match in _TOKEN_PATTERN.finditer(text_lower):
        token = match.group(0)
        stems[_stemmer.stem(token)] = token
    return stems


def find_term_matches(text_lower: str, compiled_terms: dict) -> list[str]:
    """عبارات تطبیق‌یافته (چندکلمه‌ای یا تک‌واژه با شکل صرفی) را برمی‌گرداند."""
    matches: list[str] = []

    phrase_pattern = compiled_terms["phrase_pattern"]
    if phrase_pattern:
        matches.extend(m.group(0) for m in phrase_pattern.finditer(text_lower))

    if compiled_terms["single_word_stems"]:
        stems_in_text = _tokenize_and_stem(text_lower)
        for stem, original_keyword in compiled_terms["single_word_stems"].items():
            if stem in stems_in_text:
                matches.append(original_keyword)

    return matches


def find_term_matches_with_positions(text_lower: str, compiled_terms: dict) -> list[tuple[str, int]]:
    """مثل find_term_matches اما موقعیت شروع هر تطبیق را هم برمی‌گرداند (برای بررسی دامنه‌ی نفی)."""
    matches: list[tuple[str, int]] = []

    phrase_pattern = compiled_terms["phrase_pattern"]
    if phrase_pattern:
        matches.extend((m.group(0), m.start()) for m in phrase_pattern.finditer(text_lower))

    if compiled_terms["single_word_stems"]:
        for token_match in _TOKEN_PATTERN.finditer(text_lower):
            token = token_match.group(0)
            stem = _stemmer.stem(token)
            if stem in compiled_terms["single_word_stems"]:
                matches.append((compiled_terms["single_word_stems"][stem], token_match.start()))

    return matches


def split_into_clauses(sentence: str, contrast_words: list[str] | None = None) -> list[str]:
    """جمله را در نقطه‌ی کلمات تضاد (but/however/although/...) به بند تقسیم
    می‌کند تا احساس هر بخش مستقل سنجیده شود (نیازمندی ۱۸-د و ۱۸-ز)."""
    contrast_words = contrast_words if contrast_words is not None else CONTRAST_WORDS
    if not sentence:
        return []

    pattern = r"\b(?:" + "|".join(re.escape(w) for w in contrast_words) + r")\b"
    parts = re.split(pattern, sentence, flags=re.IGNORECASE)
    return [p.strip() for p in parts if p.strip()]


class AspectMatcher:
    """موتور تطبیق جنبه: برای هر جنبه، الگوهای keywords/positive_terms/negative_terms
    را از پیش کامپایل می‌کند تا تطبیق سریع، درست، و مقاوم به شکل صرفی باشد."""

    def __init__(self, aspects_config: dict | None = None):
        self.aspects_config = aspects_config if aspects_config is not None else get_airline_aspects()
        self._compiled: dict[str, dict] = {}

        for aspect_name, cfg in self.aspects_config.items():
            if not isinstance(cfg, dict):
                continue
            self._compiled[aspect_name] = {
                "display_name": cfg.get("display_name", aspect_name),
                "rating_column": cfg.get("rating_column"),
                "keywords": compile_term_list(cfg.get("keywords") or []),
                "positive_terms": compile_term_list(cfg.get("positive_terms") or []),
                "negative_terms": compile_term_list(cfg.get("negative_terms") or []),
            }

        logger.info("AspectMatcher با %d جنبه ساخته شد.", len(self._compiled))

    @property
    def aspect_names(self) -> list[str]:
        return list(self._compiled.keys())

    def get_display_name(self, aspect_name: str) -> str:
        return self._compiled.get(aspect_name, {}).get("display_name", aspect_name)

    def get_rating_column(self, aspect_name: str) -> str | None:
        return self._compiled.get(aspect_name, {}).get("rating_column")

    def get_compiled(self, aspect_name: str) -> dict | None:
        return self._compiled.get(aspect_name)

    def find_aspects(self, text: str) -> list[tuple[str, str]]:
        """در یک متن (بند/جمله)، جنبه‌های مطرح‌شده را پیدا می‌کند.

        خروجی: لیستی از (aspect_name, matched_keyword)، حداکثر یک بار به ازای هر جنبه.

        تطبیق‌ها بین همه‌ی جنبه‌ها با هم مقایسه می‌شوند (نه هرکدام مستقل)، چون
        ممکن است یک کلمه‌ی تک‌واژه‌ی یک جنبه (مثل «cabin» برای
        aircraft_and_cleanliness) داخل یک عبارت چندکلمه‌ای جنبه‌ی دیگر (مثل
        «cabin crew» برای cabin_staff_service) هم‌پوشانی داشته باشد؛ در آن
        صورت فقط طولانی‌ترین/درست‌ترین تطبیق برنده می‌شود.
        """
        if not text:
            return []

        text_lower = text.lower()

        all_matches: list[tuple[int, int, str, str]] = []
        for aspect_name, compiled in self._compiled.items():
            for term, start in find_term_matches_with_positions(text_lower, compiled["keywords"]):
                all_matches.append((start, start + len(term), aspect_name, term))

        # طولانی‌ترین تطبیق‌ها اول تا در صورت هم‌پوشانی برنده باشند
        all_matches.sort(key=lambda m: (m[1] - m[0]), reverse=True)

        claimed_spans: list[tuple[int, int]] = []
        matched_aspects: dict[str, str] = {}

        def _overlaps(a_start: int, a_end: int, b_start: int, b_end: int) -> bool:
            return a_start < b_end and b_start < a_end

        for start, end, aspect_name, term in all_matches:
            if aspect_name in matched_aspects:
                continue
            if any(_overlaps(start, end, c_start, c_end) for c_start, c_end in claimed_spans):
                continue
            matched_aspects[aspect_name] = term
            claimed_spans.append((start, end))

        return list(matched_aspects.items())

    def get_lexicon_matches(self, text: str, aspect_name: str) -> tuple[list[tuple[str, int]], list[tuple[str, int]]]:
        """عبارات مثبت/منفیِ تطبیق‌یافته برای یک جنبه‌ی مشخص را (همراه موقعیت) برمی‌گرداند."""
        compiled = self._compiled.get(aspect_name)
        if not text or compiled is None:
            return [], []

        text_lower = text.lower()
        positive_matches = find_term_matches_with_positions(text_lower, compiled["positive_terms"])
        negative_matches = find_term_matches_with_positions(text_lower, compiled["negative_terms"])
        return positive_matches, negative_matches


if __name__ == "__main__":
    matcher = AspectMatcher()
    samples = [
        "The cabin crew were friendly, but the service was extremely slow.",
        "I selected a window seat.",
        "The seat was comfortable but the cabin was dirty.",
        "on time departure and the crew was very helpful",
    ]
    for text in samples:
        print(f"\n{text}")
        for clause in split_into_clauses(text):
            aspects = matcher.find_aspects(clause)
            print(f"  clause={clause!r} -> aspects={aspects}")
