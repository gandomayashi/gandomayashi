"""Aspect keyword/phrase matching against text, driven entirely by
config/airline_aspects.yaml so new aspects or terms can be added without any
code change. Multi-word phrases are always checked before single words by
sorting each aspect's phrase list from longest to shortest before building
the match pattern.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache

from src.config import load_aspects


@dataclass(frozen=True)
class AspectMatch:
    aspect: str
    matched_terms: tuple[str, ...]
    positive_terms: tuple[str, ...]
    negative_terms: tuple[str, ...]


def _compile_pattern(phrases: list[str]) -> re.Pattern | None:
    if not phrases:
        return None
    escaped = sorted((re.escape(p.lower()) for p in phrases), key=len, reverse=True)
    return re.compile(r"\b(" + "|".join(escaped) + r")\b", flags=re.IGNORECASE)


@lru_cache(maxsize=1)
def _compiled_aspect_patterns() -> dict[str, dict[str, re.Pattern | None]]:
    """For every aspect, compile three patterns: 'mention' (keywords +
    positive_terms + negative_terms, i.e. anything implying the aspect is
    being discussed), 'positive' and 'negative'."""
    aspects = load_aspects()
    compiled: dict[str, dict[str, re.Pattern | None]] = {}
    for aspect_id, cfg in aspects.items():
        keywords = list(cfg.get("keywords", []))
        positive_terms = list(cfg.get("positive_terms", []))
        negative_terms = list(cfg.get("negative_terms", []))
        mention_terms = keywords + positive_terms + negative_terms
        compiled[aspect_id] = {
            "mention": _compile_pattern(mention_terms),
            "positive": _compile_pattern(positive_terms),
            "negative": _compile_pattern(negative_terms),
        }
    return compiled


def get_aspect_display_names() -> dict[str, str]:
    aspects = load_aspects()
    return {aid: cfg.get("display_name", aid) for aid, cfg in aspects.items()}


def get_aspect_rating_columns() -> dict[str, str | None]:
    aspects = load_aspects()
    return {aid: cfg.get("rating_column") for aid, cfg in aspects.items()}


def match_aspects_in_text(text: str) -> dict[str, AspectMatch]:
    """Find every aspect mentioned in `text` (a sentence or clause).
    Returns a dict keyed by aspect id, present only for aspects with at
    least one match."""
    if not text:
        return {}
    text_lower = text.lower()
    patterns = _compiled_aspect_patterns()
    found: dict[str, AspectMatch] = {}

    for aspect_id, pattern_set in patterns.items():
        mention_pattern = pattern_set["mention"]
        if mention_pattern is None:
            continue
        mention_hits = mention_pattern.findall(text_lower)
        if not mention_hits:
            continue

        positive_pattern = pattern_set["positive"]
        negative_pattern = pattern_set["negative"]
        positive_hits = positive_pattern.findall(text_lower) if positive_pattern else []
        negative_hits = negative_pattern.findall(text_lower) if negative_pattern else []

        found[aspect_id] = AspectMatch(
            aspect=aspect_id,
            matched_terms=tuple(dict.fromkeys(mention_hits)),
            positive_terms=tuple(dict.fromkeys(positive_hits)),
            negative_terms=tuple(dict.fromkeys(negative_hits)),
        )
    return found


def best_matched_phrase(match: AspectMatch) -> str:
    """Pick the single most informative matched term to report: prefer a
    positive/negative phrase (more specific) over a generic keyword, and the
    longest term among ties."""
    candidates = list(match.positive_terms) + list(match.negative_terms) or list(match.matched_terms)
    return max(candidates, key=len) if candidates else ""
