"""تبدیل مدل‌های داده (dataclass) به/از دیکشنری برای ذخیره در checkpoint یا JSON."""
from __future__ import annotations

from dataclasses import asdict
from typing import Any

from models import ArticleContent, PersonMention, SearchResult, Statement


def search_result_to_dict(result: SearchResult) -> dict[str, Any]:
    return asdict(result)


def dict_to_search_result(data: dict[str, Any]) -> SearchResult:
    data = {k: v for k, v in data.items() if k != "_key"}
    return SearchResult(**data)


def article_to_dict(article: ArticleContent) -> dict[str, Any]:
    return asdict(article)


def dict_to_article(data: dict[str, Any]) -> ArticleContent:
    data = {k: v for k, v in data.items() if k != "_key"}
    return ArticleContent(**data)


def statement_to_dict(statement: Statement) -> dict[str, Any]:
    return asdict(statement)


def dict_to_statement(data: dict[str, Any]) -> Statement:
    person_data = data["person_mention"]
    article_data = data["article"]
    return Statement(
        record_id=data["record_id"],
        person_mention=PersonMention(**person_data),
        article=ArticleContent(**article_data),
        viewpoint_category=data.get("viewpoint_category", "نامشخص"),
        viewpoint_summary=data.get("viewpoint_summary", ""),
        direct_quote=data.get("direct_quote", ""),
        quote_context=data.get("quote_context", ""),
        statement_type=data.get("statement_type", "بدون انتساب روشن"),
        supporting_reasons=data.get("supporting_reasons", []),
        opposing_reasons=data.get("opposing_reasons", []),
        conditions=data.get("conditions", []),
        proposed_solution=data.get("proposed_solution", ""),
        proposed_location=data.get("proposed_location", ""),
        mentioned_risks=data.get("mentioned_risks", []),
        viewpoint_confidence=data.get("viewpoint_confidence", 0.0),
        quote_attribution_confidence=data.get("quote_attribution_confidence", 0.0),
        needs_manual_review=data.get("needs_manual_review", False),
        review_reason=data.get("review_reason", []),
        republished_urls=data.get("republished_urls", []),
        extraction_date=data.get("extraction_date", ""),
    )
