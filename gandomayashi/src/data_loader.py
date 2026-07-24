"""Discover and load per-airline review files (CSV/XLSX/XLS) into one merged
DataFrame. Designed to be resilient: an unreadable or malformed file is
logged and skipped rather than stopping the whole run, and the number of
input files is never assumed to be fixed at 14.
"""

from __future__ import annotations

import re
import uuid
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from src.config import RAW_FILE_EXTENSIONS, TEMP_FILE_PREFIX
from src.utils import get_logger

_SUFFIX_WORDS = {
    "reviews",
    "review",
    "airline",
    "airlines",
    "data",
    "dataset",
    "skytrax",
    "comments",
    "export",
    "final",
    "raw",
    "cleaned",
    "clean",
}


@dataclass
class LoadResult:
    """Outcome of loading the whole input folder."""

    data: pd.DataFrame
    file_reports: list[dict] = field(default_factory=list)
    errors: list[dict] = field(default_factory=list)


def discover_input_files(input_folder: Path) -> list[Path]:
    """Return every valid CSV/XLSX/XLS file in input_folder, ignoring Excel
    lock/temp files (the '~$' prefix) and non-file entries. Does not assume
    a fixed count."""
    logger = get_logger()
    if not input_folder.exists():
        logger.error("Input folder does not exist: %s", input_folder)
        return []

    files: list[Path] = []
    for entry in sorted(input_folder.iterdir()):
        if not entry.is_file():
            continue
        if entry.name.startswith(TEMP_FILE_PREFIX):
            continue
        if entry.suffix.lower() not in RAW_FILE_EXTENSIONS:
            continue
        files.append(entry)

    logger.info("Discovered %d candidate input file(s) in %s", len(files), input_folder)
    return files


def derive_airline_name_from_filename(path: Path) -> str:
    """Turn a filename like 'air_arabia_reviews.csv' or 'BRITISH-AIRWAYS.xlsx'
    into a human-readable airline name such as 'Air Arabia' / 'British Airways'."""
    stem = path.stem
    tokens = re.split(r"[\s_\-]+", stem)
    kept = [t for t in tokens if t.lower() not in _SUFFIX_WORDS and t.strip()]
    if not kept:
        kept = tokens
    name = " ".join(kept)
    # Title-case but keep existing all-caps acronyms (e.g. "KLM") intact.
    words = []
    for w in name.split():
        words.append(w if w.isupper() and len(w) <= 4 else w.capitalize())
    return " ".join(words) if words else stem


def read_single_file(path: Path) -> pd.DataFrame:
    """Read one CSV/XLSX/XLS file. For Excel files with multiple sheets, all
    sheets are read and concatenated (a 'source_sheet' column records which
    sheet each row came from)."""
    suffix = path.suffix.lower()
    if suffix == ".csv":
        try:
            return pd.read_csv(path, encoding="utf-8", low_memory=False)
        except UnicodeDecodeError:
            return pd.read_csv(path, encoding="latin-1", low_memory=False)

    sheets = pd.read_excel(path, sheet_name=None)
    frames = []
    for sheet_name, frame in sheets.items():
        if frame.empty:
            continue
        frame = frame.copy()
        frame["source_sheet"] = sheet_name
        frames.append(frame)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True, sort=False)


def load_all_airline_files(input_folder: Path) -> LoadResult:
    """Discover, read and merge every airline file in input_folder.

    Adds 'airline_name', 'source_file' and a unique 'review_id' to every row.
    A file that fails to read is logged in `errors` and skipped; it never
    stops the rest of the run.
    """
    logger = get_logger()
    files = discover_input_files(input_folder)
    frames: list[pd.DataFrame] = []
    file_reports: list[dict] = []
    errors: list[dict] = []

    for path in files:
        try:
            df = read_single_file(path)
            if df.empty:
                logger.warning("File produced no rows, skipping: %s", path.name)
                file_reports.append(
                    {
                        "source_file": path.name,
                        "airline_name": derive_airline_name_from_filename(path),
                        "n_rows": 0,
                        "n_columns": 0,
                        "status": "empty",
                    }
                )
                continue

            airline_name = derive_airline_name_from_filename(path)
            df["airline_name"] = airline_name
            df["source_file"] = path.name
            df["review_id"] = [f"{uuid.uuid4().hex}" for _ in range(len(df))]

            frames.append(df)
            file_reports.append(
                {
                    "source_file": path.name,
                    "airline_name": airline_name,
                    "n_rows": len(df),
                    "n_columns": df.shape[1],
                    "status": "ok",
                }
            )
            logger.info("Loaded %s -> %s (%d rows)", path.name, airline_name, len(df))
        except Exception as exc:  # noqa: BLE001 - one bad file must not stop the run
            logger.error("Failed to read file %s: %s", path.name, exc, exc_info=True)
            errors.append({"source_file": path.name, "error": str(exc)})
            file_reports.append(
                {
                    "source_file": path.name,
                    "airline_name": derive_airline_name_from_filename(path),
                    "n_rows": 0,
                    "n_columns": 0,
                    "status": "error",
                }
            )

    if frames:
        merged = pd.concat(frames, ignore_index=True, sort=False)
    else:
        merged = pd.DataFrame(columns=["airline_name", "source_file", "review_id"])

    logger.info(
        "Merged dataset: %d rows from %d file(s), %d error(s)",
        len(merged),
        len(frames),
        len(errors),
    )
    return LoadResult(data=merged, file_reports=file_reports, errors=errors)
