"""Column-name standardization and dataset inspection helpers.

Used both by the main cleaning pipeline (to normalize whatever column names
each airline's file happens to use) and by inspect_dataset.py (to report on
raw file structure before any cleaning happens).
"""

from __future__ import annotations

import re
from typing import Any

import pandas as pd

from src.config import COLUMN_ALIASES, OPTIONAL_COLUMNS, RATING_COLUMNS
from src.utils import get_logger

REQUIRED_COLUMNS = ["comment"]
KNOWN_COLUMNS = (
    ["comment", "date_flown", "type_of_traveller", "airline_name", "source_file", "review_id"]
    + RATING_COLUMNS
    + OPTIONAL_COLUMNS
)


def standardize_column_name(name: str) -> str:
    """lowercase, strip, spaces/dashes -> underscore, collapse repeats."""
    name = str(name).strip().lower()
    name = re.sub(r"[\s\-]+", "_", name)
    name = re.sub(r"[^\w]+", "", name)
    name = re.sub(r"_+", "_", name).strip("_")
    return name


def apply_column_aliases(columns: list[str]) -> dict[str, str]:
    """Build a rename map: raw column -> standardized/aliased column name."""
    rename_map: dict[str, str] = {}
    for raw_col in columns:
        standardized = standardize_column_name(raw_col)
        final = COLUMN_ALIASES.get(standardized, standardized)
        rename_map[raw_col] = final
    return rename_map


def standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Rename df's columns to their standardized/aliased form. If aliasing
    causes duplicate column names, later duplicates are suffixed to avoid
    silent data loss."""
    rename_map = apply_column_aliases(list(df.columns))
    df = df.rename(columns=rename_map)

    seen: dict[str, int] = {}
    new_columns = []
    for col in df.columns:
        if col in seen:
            seen[col] += 1
            new_columns.append(f"{col}_{seen[col]}")
        else:
            seen[col] = 0
            new_columns.append(col)
    df.columns = new_columns
    return df


def missing_required_columns(df: pd.DataFrame) -> list[str]:
    """Which of the always-needed columns are absent after standardization."""
    return [c for c in REQUIRED_COLUMNS if c not in df.columns]


def column_type_summary(df: pd.DataFrame) -> pd.DataFrame:
    """One row per column: dtype, non-null count, missing count/percent."""
    rows = []
    n = len(df)
    for col in df.columns:
        non_null = int(df[col].notna().sum())
        missing = n - non_null
        rows.append(
            {
                "column": col,
                "dtype": str(df[col].dtype),
                "non_null_count": non_null,
                "missing_count": missing,
                "missing_percent": round(100 * missing / n, 2) if n else 0.0,
            }
        )
    return pd.DataFrame(rows)


def rating_range_summary(df: pd.DataFrame, rating_columns: list[str]) -> pd.DataFrame:
    """Min/max/mean per rating column, restricted to columns actually present."""
    rows = []
    for col in rating_columns:
        if col not in df.columns:
            rows.append({"column": col, "present": False})
            continue
        numeric = pd.to_numeric(df[col], errors="coerce")
        rows.append(
            {
                "column": col,
                "present": True,
                "min": numeric.min(),
                "max": numeric.max(),
                "mean": numeric.mean(),
                "valid_count": int(numeric.notna().sum()),
            }
        )
    return pd.DataFrame(rows)


def schema_comparison(per_file_columns: dict[str, list[str]]) -> pd.DataFrame:
    """For each raw file, mark which known columns are present/absent, so
    common vs. file-specific columns are easy to spot."""
    all_cols = sorted({c for cols in per_file_columns.values() for c in cols})
    rows = []
    for col in all_cols:
        row: dict[str, Any] = {"column": col}
        for fname, cols in per_file_columns.items():
            row[fname] = col in cols
        row["present_in_n_files"] = sum(1 for cols in per_file_columns.values() if col in cols)
        rows.append(row)
    return pd.DataFrame(rows).sort_values("present_in_n_files", ascending=False).reset_index(drop=True)


def validate_dataframe(df: pd.DataFrame) -> dict[str, Any]:
    """High-level validation summary for logging purposes."""
    logger = get_logger()
    missing = missing_required_columns(df)
    if missing:
        logger.warning("Missing required column(s) after standardization: %s", missing)
    present_ratings = [c for c in RATING_COLUMNS if c in df.columns]
    logger.info(
        "Validated dataframe: %d rows, %d rating columns present (%s)",
        len(df),
        len(present_ratings),
        present_ratings,
    )
    return {
        "n_rows": len(df),
        "missing_required_columns": missing,
        "rating_columns_present": present_ratings,
    }
