"""پیاده‌سازی موتور جستجو با استفاده از SerpAPI (روش جایگزین).

SerpAPI یک سرویس واسط است که نتایج گوگل را از طریق زیرساخت خودش و بدون درگیر
کردن مستقیم IP کاربر با گوگل دریافت می‌کند. مستندات: https://serpapi.com/search-api
"""
from __future__ import annotations

from datetime import date
from urllib.parse import urlparse

import httpx

from models import SearchResult
from search.search_engine import BaseSearchEngine
from utils.logging_setup import get_logger
from utils.retry import RetryableError, retry_with_backoff

logger = get_logger("serpapi")

API_URL = "https://serpapi.com/search"


class SerpAPISearchEngine(BaseSearchEngine):
    """کلاینت SerpAPI برای دریافت نتایج جستجوی گوگل به‌صورت JSON."""

    name = "serpapi"

    def __init__(self, api_key: str, timeout: float = 20.0) -> None:
        self.api_key = api_key
        self.timeout = timeout

    @retry_with_backoff(retry_count=3, base_seconds=2.0, retry_exceptions=(RetryableError,))
    def _fetch_page(self, query: str, start_index: int) -> dict:
        params = {
            "engine": "google",
            "q": query,
            "api_key": self.api_key,
            "start": start_index,
            "hl": "fa",
            "gl": "ir",
            "num": 10,
        }
        try:
            response = httpx.get(API_URL, params=params, timeout=self.timeout)
        except (httpx.ConnectError, httpx.ConnectTimeout, httpx.ReadTimeout) as exc:
            raise RetryableError(str(exc)) from exc

        if response.status_code == 429:
            raise RetryableError("SerpAPI rate limit (429)")
        if response.status_code >= 500:
            raise RetryableError(f"SerpAPI server error ({response.status_code})")
        response.raise_for_status()
        return response.json()

    def search(self, query: str, max_results: int) -> list[SearchResult]:
        """نتایج جستجو را از SerpAPI با صفحه‌بندی دریافت می‌کند."""
        results: list[SearchResult] = []
        start_index = 0
        today = date.today().isoformat()

        while len(results) < max_results:
            try:
                data = self._fetch_page(query, start_index)
            except httpx.HTTPStatusError as exc:
                logger.error("خطای HTTP در SerpAPI برای عبارت '%s': %s", query, exc)
                break
            except RetryableError as exc:
                logger.error("خطای مکرر در SerpAPI برای عبارت '%s': %s", query, exc)
                break

            organic = data.get("organic_results", [])
            if not organic:
                break

            for item in organic:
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

            start_index += 10
            if start_index > 90:  # SerpAPI معمولاً بیش از ۱۰۰ نتیجه را پشتیبانی نمی‌کند
                break

        logger.info("SerpAPI: %d نتیجه برای عبارت '%s' دریافت شد.", len(results), query)
        return results
