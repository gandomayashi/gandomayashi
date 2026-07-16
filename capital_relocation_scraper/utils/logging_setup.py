"""پیکربندی متمرکز لاگ برای کل پروژه."""
from __future__ import annotations

import logging
import sys
from pathlib import Path


def setup_logging(log_dir: Path, level: str = "INFO") -> logging.Logger:
    """لاگر ریشه را با خروجی هم‌زمان به فایل و کنسول پیکربندی می‌کند.

    فایل لاگ با encoding UTF-8 ساخته می‌شود تا متن فارسی خراب نشود.
    """
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / "run.log"

    logger = logging.getLogger("capital_relocation")
    logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    logger.handlers.clear()

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    return logger


def get_logger(name: str) -> logging.Logger:
    """یک لاگر فرزند از لاگر اصلی پروژه برمی‌گرداند."""
    return logging.getLogger(f"capital_relocation.{name}")
