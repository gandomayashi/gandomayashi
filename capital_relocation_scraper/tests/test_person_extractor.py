"""تست‌های شناسایی نام اشخاص از متن مقاله."""
from __future__ import annotations

from extraction.person_extractor import extract_persons
from tests.conftest import make_article
from tests.sample_texts import (
    SAMPLE_ADMIN_ONLY_ARTICLE,
    SAMPLE_NO_PERSON_ARTICLE,
    SAMPLE_OPPOSE_ARTICLE,
    SAMPLE_SUPPORT_ARTICLE,
)


def test_extract_person_with_title_and_position():
    article = make_article("a1", **{"title": SAMPLE_SUPPORT_ARTICLE["title"], "text": SAMPLE_SUPPORT_ARTICLE["text"]})
    persons = extract_persons(article)
    assert len(persons) >= 1
    names = [p.normalized_person_name for p in persons]
    assert any("رضایی" in name for name in names)
    person = next(p for p in persons if "رضایی" in p.normalized_person_name)
    assert person.title_prefix == "دکتر"
    assert person.position == "کارشناس شهرسازی"
    assert person.person_confidence > 0.5


def test_extract_person_with_council_membership():
    article = make_article("a2", **{"title": SAMPLE_OPPOSE_ARTICLE["title"], "text": SAMPLE_OPPOSE_ARTICLE["text"]})
    persons = extract_persons(article)
    names = [p.normalized_person_name for p in persons]
    assert any("احمدی" in name for name in names)


def test_extract_person_with_government_expert_position():
    article = make_article("a3", **{"title": SAMPLE_ADMIN_ONLY_ARTICLE["title"], "text": SAMPLE_ADMIN_ONLY_ARTICLE["text"]})
    persons = extract_persons(article)
    names = [p.normalized_person_name for p in persons]
    assert any("نوری" in name for name in names)


def test_no_false_positive_for_organizations_only():
    article = make_article("a4", **{"title": SAMPLE_NO_PERSON_ARTICLE["title"], "text": SAMPLE_NO_PERSON_ARTICLE["text"]})
    persons = extract_persons(article)
    for person in persons:
        assert "خبرگزاری" not in person.person_name
        assert "شهرداری" not in person.person_name
        assert "سازمان" not in person.person_name
