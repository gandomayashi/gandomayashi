"""
بارگذاری و اعتبارسنجی تنظیمات پروژه.

تنظیمات غیرمحرمانه از ``config.yaml`` و کلیدهای محرمانه (API Key) از فایل
``.env`` خوانده می‌شوند. هیچ کلید API نباید مستقیماً در کد یا در config.yaml
نوشته شود.
"""
from __future__ import annotations

from pathlib import Path
from typing import Literal, Optional

import yaml
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent


class Secrets(BaseSettings):
    """کلیدهای محرمانه که فقط از فایل .env یا متغیرهای محیطی خوانده می‌شوند."""

    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    google_cse_api_key: Optional[str] = Field(default=None, alias="GOOGLE_CSE_API_KEY")
    google_cse_engine_id: Optional[str] = Field(default=None, alias="GOOGLE_CSE_ENGINE_ID")
    serpapi_api_key: Optional[str] = Field(default=None, alias="SERPAPI_API_KEY")
    bing_search_api_key: Optional[str] = Field(default=None, alias="BING_SEARCH_API_KEY")
    llm_api_key: Optional[str] = Field(default=None, alias="LLM_API_KEY")
    llm_api_base_url: Optional[str] = Field(default=None, alias="LLM_API_BASE_URL")
    llm_model_name: Optional[str] = Field(default=None, alias="LLM_MODEL_NAME")


class DateRangeConfig(BaseModel):
    start_year: Optional[int] = None
    end_year: Optional[int] = None
    calendar: Literal["jalali", "gregorian"] = "jalali"


class SearchConfig(BaseModel):
    engine: Literal["google_cse", "serpapi", "bing", "url_list"] = "google_cse"
    results_per_query: int = 20
    max_results_total: int = 500
    url_list_file: str = "data/raw/manual_urls.csv"
    date_range: DateRangeConfig = Field(default_factory=DateRangeConfig)


class QueriesConfig(BaseModel):
    file: str = "queries.txt"


class SourcesConfig(BaseModel):
    allowed_domains: list[str] = Field(default_factory=list)
    blocked_domains: list[str] = Field(default_factory=list)
    blocked_url_patterns: list[str] = Field(default_factory=list)


class ScraperConfig(BaseModel):
    request_delay_min_seconds: float = 1.5
    request_delay_max_seconds: float = 4.0
    timeout_seconds: int = 20
    retry_count: int = 3
    retry_backoff_base_seconds: float = 2.0
    concurrency: int = 4
    max_pages: int = 500
    max_results_per_query: int = 30
    user_agent: str = "CapitalRelocationResearchBot/1.0"
    respect_robots_txt: bool = True
    use_playwright_fallback: bool = False
    playwright_timeout_ms: int = 15000


class ExtractionEngineConfig(BaseModel):
    primary: str = "trafilatura"
    fallbacks: list[str] = Field(default_factory=list)


class ConfidenceThresholds(BaseModel):
    person_confidence: float = 0.55
    expertise_confidence: float = 0.5
    viewpoint_confidence: float = 0.5
    quote_attribution_confidence: float = 0.55


class OutputConfig(BaseModel):
    excel_file_name: str = "iran_capital_relocation_viewpoints.xlsx"
    output_dir: str = "data/processed"


class RunConfig(BaseModel):
    checkpoint_dir: str = "data/checkpoints"
    test_run_url_limit: int = 10
    log_dir: str = "logs"
    log_level: str = "INFO"


class LLMConfig(BaseModel):
    enabled: bool = False
    chunk_size_chars: int = 6000
    max_requests_per_run: int = 200
    cache_dir: str = "data/checkpoints/llm_cache"


class AppConfig(BaseModel):
    """پیکربندی کامل برنامه؛ ترکیبی از config.yaml و .env."""

    search: SearchConfig = Field(default_factory=SearchConfig)
    queries: QueriesConfig = Field(default_factory=QueriesConfig)
    sources: SourcesConfig = Field(default_factory=SourcesConfig)
    scraper: ScraperConfig = Field(default_factory=ScraperConfig)
    extraction_engine: ExtractionEngineConfig = Field(default_factory=ExtractionEngineConfig)
    confidence_thresholds: ConfidenceThresholds = Field(default_factory=ConfidenceThresholds)
    output: OutputConfig = Field(default_factory=OutputConfig)
    run: RunConfig = Field(default_factory=RunConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    secrets: Secrets = Field(default_factory=Secrets)

    def resolve_path(self, relative_path: str) -> Path:
        """مسیر نسبی تنظیمات را به مسیر مطلق نسبت به ریشه پروژه تبدیل می‌کند."""
        path = Path(relative_path)
        return path if path.is_absolute() else PROJECT_ROOT / path


def load_config(config_path: Optional[Path] = None) -> AppConfig:
    """فایل ``config.yaml`` را می‌خواند و همراه با اسرار .env در AppConfig برمی‌گرداند."""
    config_path = config_path or (PROJECT_ROOT / "config.yaml")
    raw: dict = {}
    if config_path.exists():
        with config_path.open("r", encoding="utf-8") as fh:
            raw = yaml.safe_load(fh) or {}
    raw["secrets"] = {}
    config = AppConfig.model_validate(raw)
    config.secrets = Secrets()
    return config
