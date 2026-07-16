"""ابزارهای مشترک تست‌ها."""
from __future__ import annotations

from models import ArticleContent


def make_article(article_id: str, title: str, text: str, **overrides) -> ArticleContent:
    """یک ArticleContent آماده برای تست با مقادیر پیش‌فرض منطقی می‌سازد."""
    defaults = dict(
        article_id=article_id,
        source_url=f"https://example.com/{article_id}",
        normalized_url=f"https://example.com/{article_id}",
        search_query="انتقال پایتخت ایران",
        search_rank=1,
        title=title,
        full_text=text,
        cleaned_text=text,
        domain="example.com",
        media_name="خبرگزاری نمونه",
        extraction_status="success",
        extraction_method="test",
        language="fa",
        text_length=len(text),
    )
    defaults.update(overrides)
    return ArticleContent(**defaults)
