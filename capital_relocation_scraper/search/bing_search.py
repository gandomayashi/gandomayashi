"""پیاده‌سازی موتور جستجو با استفاده از Bing Web Search API (روش جایگزین دیگر).

مستندات: https://learn.microsoft.com/azure/cognitive-services/bing-web-search/
"""
from __future__ import annotations

from datetime import date
from urllib.parse import urlparse

import httpx

from models import SearchResult
from search.search_engine import BaseSearchEngine
from utils.logging_setup import get_logger
from utils.retry import RetryableError, retry_with_backoff

logger = get_logger("bing_search")

API_URL = "https://api.bing.microsoft.com/v7.0/search"


class BingSearchEngine(BaseSearchEngine):
    """کلاینت Bing Web Search API."""

    name = "bing"

    def __init__(self, api_key: str, timeout: float = 15.0) -> None:
        self.api_key = api_key
        self.timeout = timeout

    @retry_with_backoff(retry_count=3, base_seconds=2.0, retry_exceptions=(RetryableError,))
    def _fetch_page(self, query: str, offset: int, count: int) -> dict:
        headers = {"Ocp-Apim-Subscription-Key": self.api_key}
        params = {"q": query, "offset": offset, "count": count, "mkt": "fa-IR"}
        try:
            response = httpx.get(API_URL, headers=headers, params=params, timeout=self.timeout)
        except (httpx.ConnectError, httpx.ConnectTimeout, httpx.ReadTimeout) as exc:
            raise RetryableError(str(exc)) from exc

        if response.status_code == 429:
            raise RetryableError("Bing rate limit (429)")
        if response.status_code >= 500:
            raise RetryableError(f"Bing server error ({response.status_code})")
        response.raise_for_status()
        return response.json()

    def search(self, query: str, max_results: int) -> list[SearchResult]:
        """نتایج جستجو را از Bing با صفحه‌بندی دریافت می‌کند."""
        results: list[SearchResult] = []
        offset = 0
        page_size = 20
        today = date.today().isoformat()

        while len(results) < max_results:
            try:
                data = self._fetch_page(query, offset, page_size)
            except httpx.HTTPStatusError as exc:
                logger.error("خطای HTTP در Bing برای عبارت '%s': %s", query, exc)
                break
            except RetryableError as exc:
                logger.error("خطای مکرر در Bing برای عبارت '%s': %s", query, exc)
                break

            web_pages = data.get("webPages", {}).get("value", [])
            if not web_pages:
                break

            for item in web_pages:
                url = item.get("url", "")
                if not url:
                    continue
                domain = urlparse(url).netloc.lower().lstrip("www.")
                results.append(
                    SearchResult(
                        search_query=query,
                        title=item.get("name", ""),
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

            offset += page_size

        logger.info("Bing: %d نتیجه برای عبارت '%s' دریافت شد.", len(results), query)
        return results
