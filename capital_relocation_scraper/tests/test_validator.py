"""تست‌های اعتبارسنجی و علامت‌گذاری بازبینی انسانی."""
from __future__ import annotations

from config import ConfidenceThresholds
from models import PersonMention, Statement, new_id
from processing.validator import validate_statement
from tests.conftest import make_article


def test_quote_not_in_source_is_flagged():
    article = make_article("v1", "خبر", "این متن اصلی مقاله است و ربطی به نقل‌قول ساختگی ندارد.")
    person = PersonMention(
        person_name="علی رضایی", normalized_person_name="علی رضایی",
        article_id="v1", source_url=article.source_url, person_confidence=0.9, expertise_confidence=0.9,
    )
    statement = Statement(
        record_id=new_id("stmt"), person_mention=person, article=article,
        direct_quote="این نقل‌قول اصلاً در متن نیست", viewpoint_category="موافق انتقال پایتخت",
        viewpoint_confidence=0.9, quote_attribution_confidence=0.9,
    )
    validated = validate_statement(statement, ConfidenceThresholds())
    assert validated.needs_manual_review is True
    assert any("نقل‌قول" in reason for reason in validated.review_reason)


def test_valid_quote_and_high_confidence_not_flagged():
    text = "علی رضایی گفت: «انتقال پایتخت ضروری است.»"
    article = make_article("v2", "خبر", text)
    person = PersonMention(
        person_name="علی رضایی", normalized_person_name="علی رضایی",
        article_id="v2", source_url=article.source_url, expertise="شهرسازی",
        person_confidence=0.9, expertise_confidence=0.9,
    )
    statement = Statement(
        record_id=new_id("stmt"), person_mention=person, article=article,
        direct_quote="انتقال پایتخت ضروری است.", viewpoint_category="موافق انتقال پایتخت",
        viewpoint_confidence=0.9, quote_attribution_confidence=0.9,
    )
    validated = validate_statement(statement, ConfidenceThresholds())
    assert validated.needs_manual_review is False
    assert validated.review_reason == []
