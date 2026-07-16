"""تست‌های استخراج تخصص و منبع آن."""
from __future__ import annotations

from extraction.expertise_extractor import enrich_person_expertise
from models import PersonMention
from tests.conftest import make_article


def test_expertise_found_in_introduction_sentence():
    text = "علی رضایی، کارشناس شهرسازی، درباره انتقال پایتخت صحبت کرد."
    article = make_article("a1", "عنوان", text)
    person = PersonMention(
        person_name="علی رضایی",
        normalized_person_name="علی رضایی",
        article_id="a1",
        source_url=article.source_url,
        position="کارشناس شهرسازی",
        introduction_sentence=text,
    )
    enriched = enrich_person_expertise(person, article)
    assert enriched.expertise == "شهرسازی"
    assert enriched.expertise_source == "عنوان فرد در نقل‌قول"
    assert enriched.expertise_confidence > 0


def test_expertise_unknown_when_not_mentioned():
    text = "علی رضایی درباره انتقال پایتخت صحبت کرد."
    article = make_article("a2", "عنوان", text)
    person = PersonMention(
        person_name="علی رضایی",
        normalized_person_name="علی رضایی",
        article_id="a2",
        source_url=article.source_url,
        introduction_sentence=text,
    )
    enriched = enrich_person_expertise(person, article)
    assert enriched.expertise == "نامشخص"
    assert enriched.expertise_source == "نامشخص"
    assert enriched.expertise_confidence == 0.0
