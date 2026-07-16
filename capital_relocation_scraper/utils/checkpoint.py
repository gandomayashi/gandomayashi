"""مدیریت checkpoint برای امکان توقف و ادامه اجرای برنامه.

هر مرحله (جستجو، دریافت صفحه، استخراج) وضعیت پیشرفت خود را در یک فایل JSON خط به
خط (JSON Lines) ذخیره می‌کند. با اجرای مجدد برنامه با گزینه ``--resume``، URLهای
قبلاً پردازش‌شده دوباره دریافت نمی‌شوند.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterator


class CheckpointStore:
    """یک فایل JSON Lines را به‌عنوان مخزن رکوردهای پردازش‌شده مدیریت می‌کند."""

    def __init__(self, checkpoint_dir: Path, name: str) -> None:
        self.checkpoint_dir = checkpoint_dir
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.path = self.checkpoint_dir / f"{name}.jsonl"
        self._processed_keys: set[str] = set()
        self._load_existing_keys()

    def _load_existing_keys(self) -> None:
        if not self.path.exists():
            return
        with self.path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue
                key = record.get("_key")
                if key:
                    self._processed_keys.add(key)

    def is_processed(self, key: str) -> bool:
        """آیا این کلید (مثلاً URL نرمال‌شده) قبلاً پردازش شده است؟"""
        return key in self._processed_keys

    def append(self, key: str, record: dict[str, Any]) -> None:
        """یک رکورد جدید را به فایل checkpoint اضافه و کلید را به‌عنوان پردازش‌شده علامت می‌زند."""
        record = dict(record)
        record["_key"] = key
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        self._processed_keys.add(key)

    def all_records(self) -> Iterator[dict[str, Any]]:
        """تمام رکوردهای ذخیره‌شده را برمی‌گرداند."""
        if not self.path.exists():
            return
        with self.path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    continue

    def clear(self) -> None:
        """فایل checkpoint را برای شروع تازه پاک می‌کند (برای اجرای بدون --resume)."""
        if self.path.exists():
            self.path.unlink()
        self._processed_keys.clear()
