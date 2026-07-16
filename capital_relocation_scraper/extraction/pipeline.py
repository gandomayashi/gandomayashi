"""ترکیب تمام ماژول‌های استخراج (اشخاص، تخصص، نقل‌قول، دیدگاه، دلایل، مکان)
برای تولید فهرست نهایی ``Statement`` از یک مقاله.
"""
from __future__ import annotations

from extraction.expertise_extractor import enrich_person_expertise
from extraction.location_extractor import extract_proposed_location
from extraction.person_extractor import extract_persons
from extraction.quote_extractor import extract_quote_for_person
from extraction.reason_extractor import extract_reasons
from extraction.viewpoint_extractor import classify_viewpoint, summarize_viewpoint
from models import ArticleContent, Statement, new_id
from utils.logging_setup import get_logger

logger = get_logger("extraction_pipeline")


def extract_statements_from_article(article: ArticleContent) -> list[Statement]:
    """یک مقاله را پردازش کرده و برای هر فرد شناسایی‌شده یک Statement می‌سازد."""
    if article.extraction_status != "success" or not article.cleaned_text:
        return []

    persons = extract_persons(article)
    statements: list[Statement] = []

    for person in persons:
        person = enrich_person_expertise(person, article)
        direct_quote, quote_context, statement_type, quote_confidence = extract_quote_for_person(
            person, article
        )
        viewpoint = classify_viewpoint(quote_context or person.introduction_sentence)
        reasons = extract_reasons(quote_context or person.introduction_sentence, viewpoint.category)
        proposed_location = extract_proposed_location(
            quote_context or person.introduction_sentence, article.cleaned_text
        )

        statement = Statement(
            record_id=new_id("stmt"),
            person_mention=person,
            article=article,
            viewpoint_category=viewpoint.category,
            viewpoint_summary=summarize_viewpoint(quote_context or person.introduction_sentence),
            direct_quote=direct_quote,
            quote_context=quote_context,
            statement_type=statement_type,
            supporting_reasons=reasons.supporting_reasons,
            opposing_reasons=reasons.opposing_reasons,
            conditions=reasons.conditions,
            proposed_solution=reasons.proposed_solution,
            proposed_location=proposed_location,
            mentioned_risks=reasons.mentioned_risks,
            viewpoint_confidence=viewpoint.confidence,
            quote_attribution_confidence=quote_confidence,
        )
        statements.append(statement)

    logger.info("مقاله %s: %d دیدگاه استخراج شد.", article.article_id, len(statements))
    return statements
