"""رابط انتزاعی موتور جستجو و کارخانه (factory) انتخاب موتور فعال.

نکته مهم: این پروژه هرگز HTML صفحه نتایج Google را مستقیماً درخواست یا پارس
نمی‌کند؛ چنین کاری می‌تواند منجر به مسدودشدن IP، نمایش کپچا یا نقض شرایط
استفاده گوگل شود. به‌جای آن از یکی از APIهای رسمی (Google Programmable
Search / Custom Search JSON API، SerpAPI، Bing Web Search API) یا از فهرست
از پیش‌تعیین‌شده URLها استفاده می‌شود. موتور فعال از ``config.yaml``
(کلید ``search.engine``) انتخاب می‌شود.
"""
from __future__ import annotations

from abc import ABC, abstractmethod

from config import AppConfig
from models import SearchResult
from utils.logging_setup import get_logger

logger = get_logger("search_engine")


class BaseSearchEngine(ABC):
    """رابط مشترکی که همه موتورهای جستجو باید پیاده‌سازی کنند."""

    name: str = "base"

    @abstractmethod
    def search(self, query: str, max_results: int) -> list[SearchResult]:
        """برای یک عبارت جستجو، فهرستی از SearchResult برمی‌گرداند."""
        raise NotImplementedError


def get_search_engine(config: AppConfig) -> BaseSearchEngine:
    """بر اساس ``config.search.engine`` نمونه موتور جستجوی مناسب را می‌سازد."""
    engine_name = config.search.engine

    if engine_name == "google_cse":
        from search.google_cse import GoogleCSESearchEngine

        if not config.secrets.google_cse_api_key or not config.secrets.google_cse_engine_id:
            raise ValueError(
                "برای استفاده از Google Custom Search API باید GOOGLE_CSE_API_KEY و "
                "GOOGLE_CSE_ENGINE_ID در فایل .env تنظیم شوند."
            )
        return GoogleCSESearchEngine(
            api_key=config.secrets.google_cse_api_key,
            engine_id=config.secrets.google_cse_engine_id,
        )

    if engine_name == "serpapi":
        from search.serpapi_search import SerpAPISearchEngine

        if not config.secrets.serpapi_api_key:
            raise ValueError("برای استفاده از SerpAPI باید SERPAPI_API_KEY در فایل .env تنظیم شود.")
        return SerpAPISearchEngine(api_key=config.secrets.serpapi_api_key)

    if engine_name == "bing":
        from search.bing_search import BingSearchEngine

        if not config.secrets.bing_search_api_key:
            raise ValueError("برای استفاده از Bing Web Search API باید BING_SEARCH_API_KEY تنظیم شود.")
        return BingSearchEngine(api_key=config.secrets.bing_search_api_key)

    if engine_name == "url_list":
        from search.url_loader import URLListSearchEngine

        url_list_path = config.resolve_path(config.search.url_list_file)
        return URLListSearchEngine(url_list_path=url_list_path)

    raise ValueError(f"موتور جستجوی نامعتبر در تنظیمات: {engine_name}")
