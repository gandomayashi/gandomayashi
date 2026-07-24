"""Central configuration loader and shared constants for the pipeline.

All other modules import paths, thresholds and lexicons from here instead of
hard-coding them, so the whole project can be reconfigured by editing
config/settings.yaml, config/airline_aspects.yaml or config/custom_stopwords.txt.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
CONFIG_DIR: Path = PROJECT_ROOT / "config"
SETTINGS_PATH: Path = CONFIG_DIR / "settings.yaml"
ASPECTS_PATH: Path = CONFIG_DIR / "airline_aspects.yaml"
STOPWORDS_PATH: Path = CONFIG_DIR / "custom_stopwords.txt"

RATING_COLUMNS: list[str] = [
    "seat_comfort",
    "cabin_staff_service",
    "food_and_beverages",
    "inflight_entertainment",
    "ground_service",
    "wifi_and_connectivity",
    "value_for_money",
]

OPTIONAL_COLUMNS: list[str] = [
    "overall_rating",
    "recommended",
    "seat_type",
    "aircraft",
    "route",
    "date_published",
    "review_title",
    "trip_verified",
]

CORE_TEXT_COLUMN = "comment"
CORE_DATE_COLUMN = "date_flown"
CORE_TRAVELLER_COLUMN = "type_of_traveller"

COLUMN_ALIASES: dict[str, str] = {
    "comments": "comment",
    "review": "comment",
    "review_text": "comment",
    "review_content": "comment",
    "customer_review": "comment",
    "content": "comment",
    "seat_comfort_rating": "seat_comfort",
    "seat_comfort": "seat_comfort",
    "cabin_staff_service": "cabin_staff_service",
    "cabin_staff_rating": "cabin_staff_service",
    "food_beverages": "food_and_beverages",
    "food_and_beverages": "food_and_beverages",
    "food_beverage": "food_and_beverages",
    "inflight_entertainment": "inflight_entertainment",
    "ground_service": "ground_service",
    "wifi_connectivity": "wifi_and_connectivity",
    "wifi_and_connectivity": "wifi_and_connectivity",
    "value_for_money": "value_for_money",
    "type_of_traveller": "type_of_traveller",
    "traveller_type": "type_of_traveller",
    "type_of_traveler": "type_of_traveller",
    "date_flown": "date_flown",
    "seat_type": "seat_type",
    "overall_rating": "overall_rating",
    "trip_verified": "trip_verified",
    "review_title": "review_title",
    "date_published": "date_published",
    "recommended": "recommended",
    "aircraft": "aircraft",
    "route": "route",
}

TRAVELLER_TYPE_MAPPING: dict[str, str] = {
    "solo leisure": "Solo Leisure",
    "solo": "Solo Leisure",
    "business": "Business",
    "business traveller": "Business",
    "business traveler": "Business",
    "couple leisure": "Couple Leisure",
    "couple": "Couple Leisure",
    "family leisure": "Family Leisure",
    "family": "Family Leisure",
}
TRAVELLER_TYPE_UNKNOWN = "Other / Unknown"

NEGATION_WORDS: set[str] = {
    "not",
    "no",
    "never",
    "without",
    "neither",
    "nor",
    "hardly",
    "barely",
    "n't",
}

INTENSIFIER_WORDS: set[str] = {
    "very",
    "extremely",
    "really",
    "highly",
    "too",
    "quite",
    "slightly",
    "somewhat",
}

CONTRAST_WORDS: set[str] = {
    "but",
    "however",
    "although",
    "though",
    "yet",
    "while",
    "despite",
}

SENTIMENT_LABELS = ("positive", "neutral", "negative")

RAW_FILE_EXTENSIONS = (".csv", ".xlsx", ".xls")
TEMP_FILE_PREFIX = "~$"


@dataclass
class Settings:
    """Typed view over config/settings.yaml."""

    raw: dict[str, Any] = field(default_factory=dict)

    @property
    def input_folder(self) -> Path:
        return Path(self.raw["paths"]["input_folder"])

    @property
    def output_folder(self) -> Path:
        p = Path(self.raw["paths"]["output_folder"])
        return p if p.is_absolute() else PROJECT_ROOT / p

    @property
    def data_folder(self) -> Path:
        p = Path(self.raw["paths"]["data_folder"])
        return p if p.is_absolute() else PROJECT_ROOT / p

    @property
    def log_folder(self) -> Path:
        p = Path(self.raw["paths"]["log_folder"])
        return p if p.is_absolute() else PROJECT_ROOT / p

    @property
    def comment_column(self) -> str:
        return self.raw["columns"]["comment"]

    @property
    def date_column(self) -> str:
        return self.raw["columns"]["date"]

    @property
    def traveller_column(self) -> str:
        return self.raw["columns"]["traveller_type"]

    @property
    def rating_columns(self) -> list[str]:
        return list(self.raw["ratings"]["columns"])

    @property
    def rating_valid_min(self) -> float:
        return float(self.raw["ratings"]["valid_min"])

    @property
    def rating_valid_max(self) -> float:
        return float(self.raw["ratings"]["valid_max"])

    @property
    def min_comment_length(self) -> int:
        return int(self.raw["text"]["minimum_comment_length"])

    @property
    def near_duplicate_threshold(self) -> int:
        return int(self.raw["text"].get("near_duplicate_threshold", 92))

    @property
    def ngram_min(self) -> int:
        return int(self.raw["text"]["ngram_min"])

    @property
    def ngram_max(self) -> int:
        return int(self.raw["text"]["ngram_max"])

    @property
    def top_words_count(self) -> int:
        return int(self.raw["text"]["top_words_count"])

    @property
    def top_bigrams_count(self) -> int:
        return int(self.raw["text"].get("top_bigrams_count", 20))

    @property
    def top_trigrams_count(self) -> int:
        return int(self.raw["text"].get("top_trigrams_count", 20))

    @property
    def sentiment_method(self) -> str:
        return self.raw["sentiment"]["method"]

    @property
    def positive_threshold(self) -> float:
        return float(self.raw["sentiment"]["positive_threshold"])

    @property
    def negative_threshold(self) -> float:
        return float(self.raw["sentiment"]["negative_threshold"])

    @property
    def sentiment_batch_size(self) -> int:
        return int(self.raw["sentiment"]["batch_size"])

    @property
    def transformer_model(self) -> str:
        return self.raw["sentiment"].get(
            "transformer_model", "distilbert-base-uncased-finetuned-sst-2-english"
        )

    @property
    def min_reviews_per_airline(self) -> int:
        return int(self.raw["analysis"]["minimum_reviews_per_airline"])

    @property
    def min_reviews_per_period(self) -> int:
        return int(self.raw["analysis"]["minimum_reviews_per_period"])

    @property
    def rolling_windows(self) -> list[int]:
        return list(self.raw["analysis"]["rolling_windows"])

    @property
    def dpi(self) -> int:
        return int(self.raw["visualization"]["dpi"])

    @property
    def image_format(self) -> str:
        return self.raw["visualization"]["image_format"]

    @property
    def background_color(self) -> str:
        return self.raw["visualization"]["background_color"]

    @property
    def figure_size(self) -> tuple[float, float]:
        return (
            float(self.raw["visualization"]["figure_width"]),
            float(self.raw["visualization"]["figure_height"]),
        )

    @property
    def close_figures_after_save(self) -> bool:
        return bool(self.raw["visualization"]["close_figures_after_save"])

    @property
    def save_svg(self) -> bool:
        return bool(self.raw["visualization"]["save_svg"])

    @property
    def random_seed(self) -> int:
        return int(self.raw["runtime"]["random_seed"])

    @property
    def log_level(self) -> str:
        return self.raw["runtime"]["log_level"]


@functools.lru_cache(maxsize=1)
def load_settings(settings_path: Path | None = None) -> Settings:
    """Load and cache config/settings.yaml as a Settings object."""
    path = settings_path or SETTINGS_PATH
    with open(path, "r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    return Settings(raw=raw)


@functools.lru_cache(maxsize=1)
def load_aspects(aspects_path: Path | None = None) -> dict[str, Any]:
    """Load config/airline_aspects.yaml as a plain dict keyed by aspect id."""
    path = aspects_path or ASPECTS_PATH
    with open(path, "r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    return data or {}


@functools.lru_cache(maxsize=1)
def load_custom_stopwords(stopwords_path: Path | None = None) -> set[str]:
    """Load config/custom_stopwords.txt, ignoring blanks and comments."""
    path = stopwords_path or STOPWORDS_PATH
    words: set[str] = set()
    if not path.exists():
        return words
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip().lower()
            if not line or line.startswith("#"):
                continue
            words.add(line)
    return words


def get_airline_name_stopwords(airline_names: list[str]) -> set[str]:
    """Break airline display names into lowercase tokens to exclude from
    word-frequency and word-cloud analysis, so airline names don't dominate
    results purely because of their own repetition."""
    tokens: set[str] = set()
    for name in airline_names:
        for tok in name.replace("-", " ").replace("_", " ").lower().split():
            if len(tok) > 2:
                tokens.add(tok)
    return tokens


def reset_caches() -> None:
    """Clear cached settings/aspects/stopwords (mainly useful in tests)."""
    load_settings.cache_clear()
    load_aspects.cache_clear()
    load_custom_stopwords.cache_clear()
