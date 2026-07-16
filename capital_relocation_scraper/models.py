"""مدل‌های داده مشترک بین ماژول‌های مختلف پروژه.

استفاده از dataclass به‌جای دیکشنری‌های آزاد باعث می‌شود ساختار داده در تمام
مراحل (جستجو، استخراج، پردازش، خروجی) یکسان و قابل اعتماد بماند.
"""
from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional


def new_id(prefix: str) -> str:
    """یک شناسه یکتا و خوانا برای رکوردها تولید می‌کند."""
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


@dataclass
class SearchResult:
    """یک ردیف خام از نتایج موتور جستجو (پیش از هر فیلتر یا حذف تکرار)."""

    search_query: str
    title: str
    url: str
    snippet: str
    rank: int
    domain: str
    search_date: str
    search_engine: str
    normalized_url: str = ""


@dataclass
class ArticleContent:
    """محتوای استخراج‌شده یک صفحه وب."""

    article_id: str
    source_url: str
    normalized_url: str
    search_query: str
    search_rank: int
    title: str = ""
    full_text: str = ""
    cleaned_text: str = ""
    author: str = ""
    publication_date: str = ""
    publication_date_jalali: str = ""
    updated_date: str = ""
    media_name: str = ""
    domain: str = ""
    subheadings: list[str] = field(default_factory=list)
    metadata: dict = field(default_factory=dict)
    json_ld: list[dict] = field(default_factory=list)
    language: str = ""
    extraction_method: str = ""
    extraction_status: str = "pending"  # pending | success | failed
    error_message: str = ""
    is_duplicate: bool = False
    duplicate_of: str = ""
    original_source_url: str = ""
    text_length: int = 0


@dataclass
class PersonMention:
    """یک نام شخص شناسایی‌شده به‌همراه اطلاعات معرفی او در یک مقاله مشخص."""

    person_name: str
    normalized_person_name: str
    article_id: str
    source_url: str
    title_prefix: str = ""  # دکتر، مهندس، حجت‌الاسلام...
    position: str = ""
    organization: str = ""
    expertise: str = "نامشخص"
    education_field: str = ""
    activity_domain: str = ""
    expertise_source: str = "نامشخص"
    introduction_sentence: str = ""
    person_confidence: float = 0.0
    expertise_confidence: float = 0.0


@dataclass
class Statement:
    """یک دیدگاه/اظهارنظر منتسب به یک شخص در یک مقاله."""

    record_id: str
    person_mention: PersonMention
    article: ArticleContent
    viewpoint_category: str = "نامشخص"
    viewpoint_summary: str = ""
    direct_quote: str = ""
    quote_context: str = ""
    statement_type: str = "بدون انتساب روشن"
    supporting_reasons: list[str] = field(default_factory=list)
    opposing_reasons: list[str] = field(default_factory=list)
    conditions: list[str] = field(default_factory=list)
    proposed_solution: str = ""
    proposed_location: str = ""
    mentioned_risks: list[str] = field(default_factory=list)
    viewpoint_confidence: float = 0.0
    quote_attribution_confidence: float = 0.0
    needs_manual_review: bool = False
    review_reason: list[str] = field(default_factory=list)
    republished_urls: list[str] = field(default_factory=list)
    extraction_date: str = field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))
