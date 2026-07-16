"""پیاده‌سازی موتور جستجو با استفاده از Google Custom Search JSON API (روش پیشنهادی اصلی).

این روش رسمی، مجاز و پایدار است چون از API رسمی گوگل استفاده می‌کند، نه اسکرپ
مستقیم صفحه نتایج. مستندات: https://developers.google.com/custom-search/v1/introduction

محدودیت‌ها:
* هر درخواست حداکثر ۱۰ نتیجه برمی‌گرداند (برای بیش از ۱۰ نتیجه باید چند درخواست
  با پارامتر ``start`` ارسال شود).
* سهمیه رایگان روزانه محدود است (پیش‌فرض ۱۰۰ درخواست در روز).
"""
from __future__ import annotations

from datetime import date
from urllib.parse import urlparse

import httpx

from models import SearchResult
from search.search_engine import BaseSearchEngine
from utils.logging_setup import get_logger
from utils.retry import RetryableError, retry_with_backoff

logger = get_logger("google_cse")

API_URL = "https://www.googleapis.com/customsearch/v1"
MAX_RESULTS_PER_REQUEST = 10


class GoogleCSESearchEngine(BaseSearchEngine):
    """کلاینت Google Programmable Search Engine (Custom Search JSON API)."""

    name = "google_cse"

    def __init__(self, api_key: str, engine_id: str, timeout: float = 15.0) -> None:
        self.api_key = api_key
        self.engine_id = engine_id
        self.timeout = timeout

    @retry_with_backoff(retry_count=3, base_seconds=2.0, retry_exceptions=(RetryableError,))
    def _fetch_page(self, query: str, start_index: int) -> dict:
        params = {
            "key": self.api_key,
            "cx": self.engine_id,
            "q": query,
            "start": start_index,
            "num": MAX_RESULTS_PER_REQUEST,
            "hl": "fa",
            "gl": "ir",
        }
        try:
            response = httpx.get(API_URL, params=params, timeout=self.timeout)
        except (httpx.ConnectError, httpx.ConnectTimeout, httpx.ReadTimeout) as exc:
            raise RetryableError(str(exc)) from exc

        if response.status_code == 429:
            raise RetryableError("Google CSE rate limit (429)")
        if response.status_code >= 500:
            raise RetryableError(f"Google CSE server error ({response.status_code})")
        response.raise_for_status()
        return response.json()

    def search(self, query: str, max_results: int) -> list[SearchResult]:
        """نتایج جستجو را برای یک عبارت با صفحه‌بندی خودکار دریافت می‌کند."""
        results: list[SearchResult] = []
        start_index = 1
        today = date.today().isoformat()

        while len(results) < max_results:
            try:
                data = self._fetch_page(query, start_index)
            except httpx.HTTPStatusError as exc:
                logger.error("خطای HTTP در Google CSE برای عبارت '%s': %s", query, exc)
                break
            except RetryableError as exc:
                logger.error("خطای مکرر در Google CSE برای عبارت '%s': %s", query, exc)
                break

            items = data.get("items", [])
            if not items:
                break

            for item in items:
                url = item.get("link", "")
                if not url:
                    continue
                domain = urlparse(url).netloc.lower().lstrip("www.")
                results.append(
                    SearchResult(
                        search_query=query,
                        title=item.get("title", ""),
                        url=url,
                        snippet=item.get("snippet", ""),
                        rank=len(results) + 1,
                        domain=domain,
                        search_date=today,
                        search_engine=self.name,
                    )
                )
                if len(results) >= max_results:
                    break

            if len(items) < MAX_RESULTS_PER_REQUEST:
                break
            start_index += MAX_RESULTS_PER_REQUEST

        logger.info("Google CSE: %d نتیجه برای عبارت '%s' دریافت شد.", len(results), query)
        return results
