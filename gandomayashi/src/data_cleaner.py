"""Data cleaning pipeline: missing-value standardization, deduplication,
rating/date coercion, airline/traveller standardization and quality flags.

Produces a cleaned DataFrame plus a log of removed rows (with reasons) so
nothing disappears silently.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime

import numpy as np
import pandas as pd
from rapidfuzz import fuzz

from src.config import (
    CORE_DATE_COLUMN,
    CORE_TEXT_COLUMN,
    CORE_TRAVELLER_COLUMN,
    RATING_COLUMNS,
    TRAVELLER_TYPE_MAPPING,
    TRAVELLER_TYPE_UNKNOWN,
    Settings,
)
from src.utils import get_logger

MISSING_PLACEHOLDERS = {
    "",
    "na",
    "n/a",
    "n.a.",
    "none",
    "null",
    "nan",
    "-",
    "--",
    "unknown",
    "not applicable",
    "not available",
}

_MONTH_MAP = {
    "jan": 1, "january": 1, "feb": 2, "february": 2, "mar": 3, "march": 3,
    "apr": 4, "april": 4, "may": 5, "jun": 6, "june": 6, "jul": 7, "july": 7,
    "aug": 8, "august": 8, "sep": 9, "sept": 9, "september": 9, "oct": 10,
    "october": 10, "nov": 11, "november": 11, "dec": 12, "december": 12,
}


@dataclass
class CleaningResult:
    data: pd.DataFrame
    removed_log: pd.DataFrame = field(default_factory=pd.DataFrame)


def _normalize_missing_strings(df: pd.DataFrame) -> pd.DataFrame:
    """Empty/whitespace-only strings and common NA placeholders -> NaN."""
    for col in df.select_dtypes(include=["object", "string"]).columns:
        stripped = df[col].apply(lambda v: v.strip() if isinstance(v, str) else v)
        is_placeholder = stripped.apply(
            lambda v: isinstance(v, str) and v.lower() in MISSING_PLACEHOLDERS
        )
        stripped = stripped.mask(is_placeholder, np.nan)
        df[col] = stripped
    return df


def parse_flexible_date(value) -> pd.Timestamp | None:
    """Parse date_flown values that may appear as 'January 2024', 'Jan 2024',
    '2024-01', '2024-01-15', '15 January 2024', or already be datetimes."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    if isinstance(value, (pd.Timestamp, datetime)):
        return pd.Timestamp(value)

    text = str(value).strip()
    if not text or text.lower() in MISSING_PLACEHOLDERS:
        return None

    text_clean = re.sub(r"\s+", " ", text)

    # "2024-01-15", "2024/01/15", "2024-01"
    m = re.match(r"^(\d{4})[-/](\d{1,2})(?:[-/](\d{1,2}))?$", text_clean)
    if m:
        year, month = int(m.group(1)), int(m.group(2))
        day = int(m.group(3)) if m.group(3) else 1
        try:
            return pd.Timestamp(year=year, month=month, day=day)
        except ValueError:
            return None

    # "January 2024", "Jan 2024"
    m = re.match(r"^([A-Za-z]+)\s+(\d{4})$", text_clean)
    if m:
        month = _MONTH_MAP.get(m.group(1).lower())
        if month:
            return pd.Timestamp(year=int(m.group(2)), month=month, day=1)

    # "15 January 2024", "15 Jan 2024"
    m = re.match(r"^(\d{1,2})\s+([A-Za-z]+)\s+(\d{4})$", text_clean)
    if m:
        month = _MONTH_MAP.get(m.group(2).lower())
        if month:
            try:
                return pd.Timestamp(year=int(m.group(3)), month=month, day=int(m.group(1)))
            except ValueError:
                return None

    # Fall back to pandas' own parser (handles many remaining formats).
    parsed = pd.to_datetime(text_clean, errors="coerce", dayfirst=False)
    return None if pd.isna(parsed) else parsed


def standardize_traveller_type(value) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return TRAVELLER_TYPE_UNKNOWN
    key = str(value).strip().lower()
    if not key:
        return TRAVELLER_TYPE_UNKNOWN
    return TRAVELLER_TYPE_MAPPING.get(key, TRAVELLER_TYPE_UNKNOWN)


def standardize_airline_name(name: str) -> str:
    if not isinstance(name, str):
        return str(name)
    words = [w if (w.isupper() and len(w) <= 4) else w.capitalize() for w in name.strip().split()]
    return " ".join(words)


def _basic_text_clean(text: str) -> str:
    """Light-touch cleaning that preserves case and meaning: strip HTML tags,
    URLs, emails, collapse whitespace. Deeper NLP cleaning happens in
    text_preprocessor.py."""
    if not isinstance(text, str):
        return ""
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"\S+@\S+\.\S+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def clean_dataset(df: pd.DataFrame, settings: Settings) -> CleaningResult:
    """Run the full cleaning pipeline described in the project spec (section 6)."""
    logger = get_logger()
    removed_rows: list[dict] = []
    df = df.copy()

    # 1. Drop rows that are entirely empty.
    fully_empty_mask = df.isna().all(axis=1)
    for rid in df.loc[fully_empty_mask, "review_id"] if "review_id" in df.columns else []:
        removed_rows.append({"review_id": rid, "reason": "fully_empty_row"})
    df = df.loc[~fully_empty_mask].copy()

    # 2. Normalize missing-value placeholders across all text columns.
    df = _normalize_missing_strings(df)

    comment_col = settings.comment_column if settings.comment_column in df.columns else CORE_TEXT_COLUMN
    if comment_col not in df.columns:
        df[comment_col] = np.nan

    # 3. Preserve original comment text, build a lightly-cleaned canonical version.
    df["comment_original"] = df[comment_col]
    df["comment_clean"] = df[comment_col].apply(_basic_text_clean)

    # 4. Exact duplicate detection (same airline + same cleaned comment) -> drop.
    dup_key = df["airline_name"].astype(str) + "||" + df["comment_clean"].astype(str)
    is_exact_dup = dup_key.duplicated(keep="first") & df["comment_clean"].str.len().gt(0)
    df["is_duplicate_comment"] = is_exact_dup
    for rid in df.loc[is_exact_dup, "review_id"]:
        removed_rows.append({"review_id": rid, "reason": "exact_duplicate_comment"})
    kept_mask = ~is_exact_dup
    df = df.loc[kept_mask].copy()

    # 5. Near-duplicate flagging (fuzzy match within the same airline), kept but flagged.
    df["is_near_duplicate"] = False
    threshold = settings.near_duplicate_threshold
    for _, group in df.groupby("airline_name"):
        texts = group["comment_clean"].fillna("").tolist()
        idx = group.index.tolist()
        seen: list[str] = []
        seen_idx: list[int] = []
        for i, text in zip(idx, texts):
            if len(text) < 20:
                continue
            is_near = any(fuzz.ratio(text, prev) >= threshold for prev in seen[-50:])
            if is_near:
                df.at[i, "is_near_duplicate"] = True
            seen.append(text)
            seen_idx.append(i)

    # 6. Comment validity flag (short/empty comments identified, not dropped).
    min_len = settings.min_comment_length
    word_counts = df["comment_clean"].fillna("").str.split().apply(len)
    df["is_valid_comment"] = (df["comment_clean"].fillna("").str.len() > 0) & (word_counts >= 3) & (
        df["comment_clean"].fillna("").str.len() >= min_len
    )

    # 7. Ratings -> numeric, out-of-range values become NaN (logged, not dropped).
    present_rating_cols = [c for c in RATING_COLUMNS if c in df.columns]
    out_of_range_count = 0
    for col in present_rating_cols:
        numeric = pd.to_numeric(df[col], errors="coerce")
        out_of_range = numeric.notna() & (
            (numeric < settings.rating_valid_min) | (numeric > settings.rating_valid_max)
        )
        out_of_range_count += int(out_of_range.sum())
        numeric = numeric.mask(out_of_range, np.nan)
        df[col] = numeric
    df["valid_rating_count"] = df[present_rating_cols].notna().sum(axis=1) if present_rating_cols else 0

    # 8. Dates -> datetime, with a validity flag instead of dropping bad rows.
    date_col = settings.date_column if settings.date_column in df.columns else CORE_DATE_COLUMN
    if date_col not in df.columns:
        df[date_col] = np.nan
    df[date_col] = df[date_col].apply(parse_flexible_date)
    df["has_valid_date"] = df[date_col].notna()

    # 9. Standardize airline name and traveller type.
    df["airline_name"] = df["airline_name"].apply(standardize_airline_name)
    traveller_col = (
        settings.traveller_column if settings.traveller_column in df.columns else CORE_TRAVELLER_COLUMN
    )
    if traveller_col not in df.columns:
        df[traveller_col] = TRAVELLER_TYPE_UNKNOWN
    df[traveller_col] = df[traveller_col].apply(standardize_traveller_type)

    # 10. Overall data-quality flag summarizing the checks above.
    def _quality_flag(row: pd.Series) -> str:
        issues = []
        if not row["is_valid_comment"]:
            issues.append("short_or_invalid_comment")
        if not row["has_valid_date"]:
            issues.append("missing_or_invalid_date")
        if row["valid_rating_count"] == 0:
            issues.append("no_valid_ratings")
        if row.get("is_near_duplicate", False):
            issues.append("near_duplicate")
        return "ok" if not issues else ";".join(issues)

    df["data_quality_flag"] = df.apply(_quality_flag, axis=1)

    removed_log = pd.DataFrame(removed_rows)
    logger.info(
        "Cleaning complete: %d rows kept, %d exact duplicates removed, %d out-of-range ratings nulled",
        len(df),
        int(is_exact_dup.sum()),
        out_of_range_count,
    )
    return CleaningResult(data=df.reset_index(drop=True), removed_log=removed_log)
