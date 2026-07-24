"""Shared helper functions: logging setup, filesystem helpers, timers."""

from __future__ import annotations

import logging
import re
import time
import unicodedata
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import numpy as np

_LOGGER_CONFIGURED = False


def setup_logging(log_folder: Path, log_level: str = "INFO") -> logging.Logger:
    """Configure the project-wide logger, writing to logs/airline_text_analysis.log
    and echoing to the console. Safe to call multiple times."""
    global _LOGGER_CONFIGURED
    log_folder.mkdir(parents=True, exist_ok=True)
    log_path = log_folder / "airline_text_analysis.log"

    logger = logging.getLogger("airline_analysis")
    logger.setLevel(getattr(logging, log_level.upper(), logging.INFO))

    if not _LOGGER_CONFIGURED:
        formatter = logging.Formatter(
            "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        file_handler = logging.FileHandler(log_path, encoding="utf-8")
        file_handler.setFormatter(formatter)
        console_handler = logging.StreamHandler()
        console_handler.setFormatter(formatter)

        logger.addHandler(file_handler)
        logger.addHandler(console_handler)
        logger.propagate = False
        _LOGGER_CONFIGURED = True

    return logger


def get_logger() -> logging.Logger:
    """Return the shared project logger, configuring a basic default if
    setup_logging() has not been called yet (e.g. in tests)."""
    logger = logging.getLogger("airline_analysis")
    if not logger.handlers:
        return setup_logging(Path("logs"))
    return logger


@contextmanager
def log_step_duration(step_name: str) -> Iterator[None]:
    """Context manager that logs how long a pipeline step took, and logs
    (without re-raising failure) any exception so one failing step does not
    silently disappear from the log."""
    logger = get_logger()
    start = time.perf_counter()
    logger.info("Starting step: %s", step_name)
    try:
        yield
    except Exception:
        logger.exception("Step failed: %s", step_name)
        raise
    finally:
        elapsed = time.perf_counter() - start
        logger.info("Finished step: %s (%.2fs)", step_name, elapsed)


def ensure_dir(path: Path) -> Path:
    """Create a directory (and parents) if missing, then return it."""
    path.mkdir(parents=True, exist_ok=True)
    return path


_SAFE_NAME_RE = re.compile(r"[^a-z0-9_]+")


def safe_slug(name: str) -> str:
    """Turn an arbitrary label (e.g. an airline name) into a filesystem- and
    sheet-name-safe lowercase slug with underscores."""
    normalized = unicodedata.normalize("NFKD", str(name))
    normalized = normalized.encode("ascii", "ignore").decode("ascii")
    normalized = normalized.strip().lower().replace(" ", "_").replace("-", "_")
    normalized = _SAFE_NAME_RE.sub("_", normalized)
    normalized = re.sub(r"_+", "_", normalized).strip("_")
    return normalized or "unknown"


def excel_sheet_name(name: str, max_len: int = 31) -> str:
    """Excel sheet names are capped at 31 characters and cannot contain
    []:*?/\\ characters."""
    cleaned = re.sub(r"[\[\]:*?/\\]", "_", str(name))
    return cleaned[:max_len]


def as_token_list(value) -> list:
    """Normalize a token/sentence column value back to a plain Python list.
    Parquet round-trips list-valued columns back as numpy arrays rather than
    lists, so downstream code should use this instead of isinstance(x, list)."""
    if isinstance(value, list):
        return value
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, tuple):
        return list(value)
    return []


def safe_call(logger: logging.Logger, description: str, func, *args, **kwargs):
    """Run func(*args, **kwargs), logging and swallowing any exception so a
    single failing chart/export/file never stops the whole pipeline. Returns
    the function's result, or None on failure."""
    try:
        return func(*args, **kwargs)
    except Exception as exc:  # noqa: BLE001 - intentional broad catch, logged
        logger.error("Failed: %s -> %s", description, exc, exc_info=True)
        return None
