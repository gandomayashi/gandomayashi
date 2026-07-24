"""Detect the language of each review comment.

Uses ``langdetect`` (as specified) when it is importable. Some environments
(older/patched setuptools) fail to build langdetect's legacy sdist; in that
case this module falls back to ``py3langid`` if available, and finally to a
simple Latin-script heuristic so the pipeline never hard-fails on this step.

Non-English comments are never dropped — only flagged — so they stay
available for optional translation or dashboard filtering later.
"""

from __future__ import annotations

import math
import re

import pandas as pd

from src.config import setup_logging

logger = setup_logging()

_BACKEND = "heuristic"

try:
    from langdetect import DetectorFactory, detect_langs

    DetectorFactory.seed = 42  # برای نتیجه‌ی قابل تکرار
    _BACKEND = "langdetect"
except ImportError:
    try:
        import py3langid

        _BACKEND = "py3langid"
    except ImportError:
        _BACKEND = "heuristic"

logger.info("زبان‌یاب انتخاب‌شده برای این اجرا: %s", _BACKEND)

_LATIN_LETTER_PATTERN = re.compile(r"[A-Za-z]")


def _detect_with_langdetect(text: str) -> tuple[str, float]:
    candidates = detect_langs(text)
    top = candidates[0]
    return top.lang, round(float(top.prob), 3)


def _detect_with_py3langid(text: str) -> tuple[str, float]:
    ranked = py3langid.rank(text)
    scores = [score for _, score in ranked]
    max_score = max(scores)
    exp_scores = [math.exp(score - max_score) for score in scores]
    total = sum(exp_scores)
    top_lang = ranked[0][0]
    top_confidence = exp_scores[0] / total if total else 0.0
    return top_lang, round(top_confidence, 3)


def _detect_with_heuristic(text: str) -> tuple[str, float]:
    """اگر هیچ کتابخانه‌ای در دسترس نبود: نسبت حروف لاتین را به‌عنوان سیگنال ساده استفاده می‌کند."""
    letters = re.findall(r"[^\W\d_]", text, flags=re.UNICODE)
    if not letters:
        return "unknown", 0.0
    latin_letters = _LATIN_LETTER_PATTERN.findall(text)
    latin_ratio = len(latin_letters) / len(letters)
    lang = "en" if latin_ratio >= 0.6 else "unknown"
    return lang, round(latin_ratio, 3)


def detect_language(text: str) -> tuple[str, float]:
    """زبان یک متن را تشخیص می‌دهد. خروجی: (کد زبان، میزان اطمینان بین ۰ تا ۱)."""
    if not isinstance(text, str) or not text.strip():
        return "unknown", 0.0

    try:
        if _BACKEND == "langdetect":
            return _detect_with_langdetect(text)
        if _BACKEND == "py3langid":
            return _detect_with_py3langid(text)
        return _detect_with_heuristic(text)
    except Exception as error:
        logger.debug("تشخیص زبان برای یک متن شکست خورد: %s", error)
        return "unknown", 0.0


def add_language_columns(df: pd.DataFrame, text_column: str = "comment_clean") -> pd.DataFrame:
    """ستون‌های ``detected_language`` و ``language_confidence`` را اضافه می‌کند.

    نظرات غیرانگلیسی حذف نمی‌شوند؛ فقط علامت‌گذاری می‌شوند تا در تحلیل و
    داشبورد قابل فیلتر باشند.
    """
    df = df.copy()
    if text_column not in df.columns:
        df["detected_language"] = "unknown"
        df["language_confidence"] = 0.0
        return df

    results = df[text_column].fillna("").astype(str).apply(detect_language)
    df["detected_language"] = results.apply(lambda r: r[0])
    df["language_confidence"] = results.apply(lambda r: r[1])

    non_english_share = (df["detected_language"] != "en").mean() if len(df) else 0.0
    logger.info("تشخیص زبان پایان یافت: %.1f%% از نظرات غیرانگلیسی تشخیص داده شدند.", non_english_share * 100)

    return df


if __name__ == "__main__":
    samples = pd.DataFrame({
        "comment_clean": [
            "the flight was excellent and the crew was very friendly",
            "le vol etait tres bien personnel sympathique",
            "",
            None,
        ]
    })
    result = add_language_columns(samples)
    print(f"backend: {_BACKEND}")
    print(result.to_string(index=False))
