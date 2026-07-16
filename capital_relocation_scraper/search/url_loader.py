"""دریافت فهرست URL از فایل CSV یا Excel به‌جای جستجوی آنلاین.

این روش وقتی مفید است که:
* به هیچ API جستجویی دسترسی نیست.
* فهرست URLها از قبل توسط پژوهشگر گردآوری شده است.
* می‌خواهیم روی مجموعه‌ای مشخص و کنترل‌شده از منابع کار کنیم.

فرمت فایل ورودی (CSV یا XLSX) باید حداقل ستون ``url`` را داشته باشد. ستون‌های
اختیاری: ``query``، ``title``، ``snippet``.
"""
from __future__ import annotations

from datetime import date
from pathlib import Path
from urllib.parse import urlparse

import pandas as pd

from models import SearchResult
from search.search_engine import BaseSearchEngine
from utils.logging_setup import get_logger

logger = get_logger("url_loader")


class URLListSearchEngine(BaseSearchEngine):
    """فهرست URL از پیش آماده را همانند نتایج یک موتور جستجو ارائه می‌دهد."""

    name = "url_list"

    def __init__(self, url_list_path: Path) -> None:
        self.url_list_path = url_list_path

    def _load_dataframe(self) -> pd.DataFrame:
        if not self.url_list_path.exists():
            raise FileNotFoundError(
                f"فایل فهرست URL یافت نشد: {self.url_list_path}. "
                "یک فایل CSV یا Excel با ستون 'url' در این مسیر قرار دهید."
            )
        if self.url_list_path.suffix.lower() in {".xlsx", ".xls"}:
            return pd.read_excel(self.url_list_path)
        return pd.read_csv(self.url_list_path, encoding="utf-8")

    def search(self, query: str, max_results: int) -> list[SearchResult]:
        """ردیف‌های مربوط به یک عبارت جستجوی خاص (یا همه ردیف‌ها) را برمی‌گرداند.

        اگر فایل ورودی ستون ``query`` نداشته باشد یا خالی باشد، تمام URLها برای
        هر عبارت جستجو بازگردانده می‌شوند (فیلتر توسط لایه بالاتر انجام می‌شود).
        """
        df = self._load_dataframe()
        if "url" not in df.columns:
            raise ValueError("فایل فهرست URL باید ستونی به نام 'url' داشته باشد.")

        if "query" in df.columns and df["query"].notna().any():
            df = df[df["query"].astype(str) == query]

        today = date.today().isoformat()
        results: list[SearchResult] = []
        for idx, row in df.head(max_results).iterrows():
            url = str(row["url"]).strip()
            if not url:
                continue
            domain = urlparse(url).netloc.lower().lstrip("www.")
            results.append(
                SearchResult(
                    search_query=query,
                    title=str(row.get("title", "")) if "title" in df.columns else "",
                    url=url,
                    snippet=str(row.get("snippet", "")) if "snippet" in df.columns else "",
                    rank=len(results) + 1,
                    domain=domain,
                    search_date=today,
                    search_engine=self.name,
                )
            )
        logger.info("URL list: %d نتیجه از فایل محلی برای عبارت '%s' بارگذاری شد.", len(results), query)
        return results
