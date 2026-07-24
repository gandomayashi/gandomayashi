"""Project-wide configuration loader.

Reads config/settings.yaml and config/airline_aspects.yaml and exposes the
typed constants used across the whole pipeline (rating columns, weights,
column-name aliases, valid rating range, ...).
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = PROJECT_ROOT / "config"
SETTINGS_PATH = CONFIG_DIR / "settings.yaml"
AIRLINE_ASPECTS_PATH = CONFIG_DIR / "airline_aspects.yaml"
CUSTOM_STOPWORDS_PATH = CONFIG_DIR / "custom_stopwords.txt"

LOGS_DIR = PROJECT_ROOT / "logs"
DEFAULT_OUTPUTS_DIR = PROJECT_ROOT / "outputs"

# ستون‌های امتیازی عددی Skytrax (بازه‌ی معتبر پیش‌فرض: ۱ تا ۵)
RATING_COLUMNS = [
    "seat_comfort",
    "cabin_staff_service",
    "food_and_beverages",
    "inflight_entertainment",
    "ground_service",
    "wifi_and_connectivity",
    "value_for_money",
]

RATING_WEIGHTS = {
    "seat_comfort": 1.0,
    "cabin_staff_service": 1.2,
    "food_and_beverages": 0.8,
    "inflight_entertainment": 0.7,
    "ground_service": 1.1,
    "wifi_and_connectivity": 0.5,
    "value_for_money": 1.2,
}

# نگاشت نام‌های ناهمگون ستون‌ها (بعد از lowercase/underscore شدن) به نام استاندارد
COLUMN_ALIASES = {
    "comments": "comment",
    "review": "comment",
    "review_text": "comment",
    "seat_comfort": "seat_comfort",
    "cabin_staff_service": "cabin_staff_service",
    "food_beverages": "food_and_beverages",
    "food_&_beverages": "food_and_beverages",
    "inflight_entertainment": "inflight_entertainment",
    "ground_service": "ground_service",
    "wifi_connectivity": "wifi_and_connectivity",
    "value_for_money": "value_for_money",
    "type_of_traveller": "type_of_traveller",
    "traveller_type": "type_of_traveller",
    "seat_type": "seat_type",
    "date_flown": "date_flown",
}

TRAVELLER_TYPE_MAPPING = {
    "solo leisure": "Solo Leisure",
    "solo": "Solo Leisure",
    "business": "Business",
    "business traveller": "Business",
    "couple leisure": "Couple Leisure",
    "couple": "Couple Leisure",
    "family leisure": "Family Leisure",
    "family": "Family Leisure",
}

SEAT_TYPE_MAPPING = {
    "economy": "Economy Class",
    "economy class": "Economy Class",
    "eco": "Economy Class",
    "premium economy": "Premium Economy",
    "premium economy class": "Premium Economy",
    "premium eco": "Premium Economy",
    "prem eco": "Premium Economy",
    "premeco": "Premium Economy",
    "business": "Business Class",
    "business class": "Business Class",
    "biz": "Business Class",
    "biz class": "Business Class",
    "first": "First Class",
    "first class": "First Class",
}

# این کلمات هنگام حذف stopword عمومی نگه داشته می‌شوند چون برای تحلیل احساس
# حیاتی‌اند (منفی‌ساز، تشدیدکننده، تضاد).
NEGATION_WORDS = ["not", "no", "never", "neither", "nor", "without", "hardly", "barely"]
INTENSIFIER_WORDS = ["very", "extremely", "really", "highly", "absolutely", "too", "quite", "slightly", "somewhat"]
CONTRAST_WORDS = ["but", "however", "although", "though", "yet", "while", "despite"]

VALID_RATING_MIN = 1
VALID_RATING_MAX = 5
MINIMUM_AVAILABLE_RATINGS = 2
MIN_REVIEWS_PER_PERIOD = 10
MIN_REVIEWS_PER_AIRLINE = 20

# ستون‌های "مورد انتظار" که بازرسی اولیه و تطبیق فازی نام ستون‌ها روی آن‌ها انجام می‌شود
EXPECTED_TEXT_COLUMNS = ["comment"]
EXPECTED_CATEGORICAL_COLUMNS = ["type_of_traveller", "seat_type"]
EXPECTED_DATE_COLUMNS = ["date_flown"]
EXPECTED_ID_COLUMNS = ["airline"]

ALL_EXPECTED_COLUMNS = (
    EXPECTED_TEXT_COLUMNS
    + RATING_COLUMNS
    + EXPECTED_CATEGORICAL_COLUMNS
    + EXPECTED_DATE_COLUMNS
    + EXPECTED_ID_COLUMNS
)


def load_yaml(path: Path) -> dict[str, Any]:
    """یک فایل YAML را می‌خواند؛ اگر وجود نداشت دیکشنری خالی برمی‌گرداند (کرش نمی‌کند)."""
    if not path.exists():
        logging.warning("فایل تنظیمات پیدا نشد: %s", path)
        return {}
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def get_settings() -> dict[str, Any]:
    """محتوای کامل config/settings.yaml را برمی‌گرداند."""
    return load_yaml(SETTINGS_PATH)


def get_input_folder() -> Path:
    """پوشه‌ی ورودی فایل‌های خام را از settings.yaml می‌خواند."""
    settings = get_settings()
    configured = settings.get("paths", {}).get("input_folder")
    if configured:
        return Path(configured)
    return PROJECT_ROOT / "data" / "raw"


def get_output_folder() -> Path:
    """پوشه‌ی خروجی را از settings.yaml می‌خواند (نسبی به ریشه‌ی پروژه در صورت نیاز)."""
    settings = get_settings()
    configured = settings.get("paths", {}).get("output_folder", "outputs")
    path = Path(configured)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path


def get_airline_aspects() -> dict[str, Any]:
    """محتوای config/airline_aspects.yaml را برمی‌گرداند."""
    return load_yaml(AIRLINE_ASPECTS_PATH)


def get_custom_stopwords() -> set[str]:
    """کلمات داخل config/custom_stopwords.txt را می‌خواند (خطوط خالی و # نادیده گرفته می‌شوند)."""
    if not CUSTOM_STOPWORDS_PATH.exists():
        return set()

    words: set[str] = set()
    with open(CUSTOM_STOPWORDS_PATH, encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if stripped and not stripped.startswith("#"):
                words.add(stripped.lower())
    return words


def setup_logging(log_file: str = "airline_analysis.log", level: str = "INFO") -> logging.Logger:
    """لاگر پروژه را با خروجی هم‌زمان کنسول و logs/airline_analysis.log تنظیم می‌کند."""
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("skytrax_analysis")
    logger.setLevel(getattr(logging, level.upper(), logging.INFO))

    if not logger.handlers:
        formatter = logging.Formatter("%(asctime)s | %(levelname)-8s | %(name)s | %(message)s")

        file_handler = logging.FileHandler(LOGS_DIR / log_file, encoding="utf-8")
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

        console_handler = logging.StreamHandler()
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)

    return logger
