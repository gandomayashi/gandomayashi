"""دریافت HTML صفحات وب با رعایت robots.txt، تأخیر تصادفی و retry.

این ماژول فقط مسئول دریافت HTML خام است؛ استخراج متن مقاله در
``article_extractor.py`` انجام می‌شود.
"""
from __future__ import annotations

import urllib.robotparser
from dataclasses import dataclass
from urllib.parse import urlparse

import httpx

from config import ScraperConfig
from utils.logging_setup import get_logger
from utils.retry import RetryableError, random_delay, retry_with_backoff

logger = get_logger("page_fetcher")


@dataclass
class FetchResult:
    url: str
    final_url: str
    status_code: int
    html: str = ""
    success: bool = False
    error_type: str = ""
    error_message: str = ""
    used_playwright: bool = False


class RobotsChecker:
    """بررسی مجاز بودن دریافت یک URL بر اساس robots.txt سایت، با کش در حافظه."""

    def __init__(self, user_agent: str, timeout: float = 10.0) -> None:
        self.user_agent = user_agent
        self.timeout = timeout
        self._cache: dict[str, urllib.robotparser.RobotFileParser] = {}

    def _get_parser(self, domain_root: str) -> urllib.robotparser.RobotFileParser:
        if domain_root not in self._cache:
            parser = urllib.robotparser.RobotFileParser()
            robots_url = f"{domain_root}/robots.txt"
            try:
                response = httpx.get(robots_url, timeout=self.timeout, follow_redirects=True)
                if response.status_code == 200:
                    parser.parse(response.text.splitlines())
                else:
                    parser.parse([])  # هیچ محدودیتی فرض می‌شود
            except httpx.HTTPError:
                parser.parse([])
            self._cache[domain_root] = parser
        return self._cache[domain_root]

    def is_allowed(self, url: str) -> bool:
        """آیا این URL طبق robots.txt سایت برای خزیدن مجاز است؟"""
        parsed = urlparse(url)
        domain_root = f"{parsed.scheme}://{parsed.netloc}"
        parser = self._get_parser(domain_root)
        try:
            return parser.can_fetch(self.user_agent, url)
        except Exception:  # noqa: BLE001
            return True


class PageFetcher:
    """دریافت صفحات وب با httpx و در صورت نیاز Playwright برای صفحات JavaScript-محور."""

    def __init__(self, config: ScraperConfig) -> None:
        self.config = config
        self.robots_checker = RobotsChecker(user_agent=config.user_agent)
        self._client = httpx.Client(
            headers={"User-Agent": config.user_agent, "Accept-Language": "fa-IR,fa;q=0.9,en;q=0.5"},
            timeout=config.timeout_seconds,
            follow_redirects=True,
        )

    def close(self) -> None:
        self._client.close()

    @retry_with_backoff(retry_count=3, base_seconds=2.0, retry_exceptions=(RetryableError,))
    def _get(self, url: str) -> httpx.Response:
        try:
            response = self._client.get(url)
        except httpx.ConnectTimeout as exc:
            raise RetryableError(f"timeout: {exc}") from exc
        except httpx.ReadTimeout as exc:
            raise RetryableError(f"timeout: {exc}") from exc
        except httpx.ConnectError as exc:
            raise RetryableError(f"connection error: {exc}") from exc
        except httpx.RemoteProtocolError as exc:
            raise RetryableError(f"protocol error: {exc}") from exc

        if response.status_code == 429:
            raise RetryableError("429 too many requests")
        if response.status_code >= 500:
            raise RetryableError(f"server error {response.status_code}")
        return response

    def fetch(self, url: str) -> FetchResult:
        """یک URL را دریافت می‌کند و نتیجه (موفق یا نوع خطا) را برمی‌گرداند."""
        if self.config.respect_robots_txt and not self.robots_checker.is_allowed(url):
            logger.info("دریافت %s به دلیل robots.txt رد شد.", url)
            return FetchResult(
                url=url, final_url=url, status_code=0, success=False,
                error_type="robots_disallowed", error_message="robots.txt دسترسی را رد کرد",
            )

        random_delay(self.config.request_delay_min_seconds, self.config.request_delay_max_seconds)

        try:
            response = self._get(url)
        except RetryableError as exc:
            error_type = "timeout" if "timeout" in str(exc) else "connection_error"
            logger.error("دریافت %s پس از تلاش مجدد ناموفق بود: %s", url, exc)
            return FetchResult(
                url=url, final_url=url, status_code=0, success=False,
                error_type=error_type, error_message=str(exc),
            )
        except httpx.HTTPError as exc:
            return FetchResult(
                url=url, final_url=url, status_code=0, success=False,
                error_type="ssl_error" if "SSL" in str(exc) else "http_error",
                error_message=str(exc),
            )

        if response.status_code == 403:
            return FetchResult(
                url=url, final_url=str(response.url), status_code=403, success=False,
                error_type="forbidden_403", error_message="دسترسی به صفحه رد شد (403)",
            )
        if response.status_code == 404:
            return FetchResult(
                url=url, final_url=str(response.url), status_code=404, success=False,
                error_type="not_found_404", error_message="صفحه یافت نشد (404)",
            )
        if response.status_code != 200:
            return FetchResult(
                url=url, final_url=str(response.url), status_code=response.status_code,
                success=False, error_type="http_error",
                error_message=f"کد وضعیت غیرمنتظره: {response.status_code}",
            )

        html = response.text
        if not html or len(html.strip()) < 50:
            return FetchResult(
                url=url, final_url=str(response.url), status_code=200, success=False,
                error_type="empty_content", error_message="محتوای صفحه خالی یا بسیار کوتاه است",
            )

        return FetchResult(
            url=url, final_url=str(response.url), status_code=200, html=html, success=True,
        )

    def fetch_with_playwright(self, url: str) -> FetchResult:
        """برای صفحات JavaScript-محور، با Playwright صفحه را رندر و HTML نهایی را برمی‌گرداند.

        این تابع فقط زمانی فراخوانی می‌شود که ``use_playwright_fallback`` فعال باشد
        و روش عادی httpx محتوای کافی برنگرداند.
        """
        try:
            from playwright.sync_api import sync_playwright
        except ImportError:
            return FetchResult(
                url=url, final_url=url, status_code=0, success=False,
                error_type="javascript_page",
                error_message="Playwright نصب نشده است؛ صفحه JavaScript-محور قابل رندر نیست.",
            )

        try:
            with sync_playwright() as p:
                browser = p.chromium.launch()
                page = browser.new_page(user_agent=self.config.user_agent)
                page.goto(url, timeout=self.config.playwright_timeout_ms)
                html = page.content()
                final_url = page.url
                browser.close()
            return FetchResult(
                url=url, final_url=final_url, status_code=200, html=html,
                success=True, used_playwright=True,
            )
        except Exception as exc:  # noqa: BLE001
            logger.error("رندر Playwright برای %s ناموفق بود: %s", url, exc)
            return FetchResult(
                url=url, final_url=url, status_code=0, success=False,
                error_type="javascript_page", error_message=str(exc),
            )
