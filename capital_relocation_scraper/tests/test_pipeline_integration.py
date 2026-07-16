"""تست یکپارچه: از متن خام مقاله تا تولید Statement نهایی."""
from __future__ import annotations

from extraction.pipeline import extract_statements_from_article
from tests.conftest import make_article
from tests.sample_texts import (
    SAMPLE_DECENTRALIZATION_ARTICLE,
    SAMPLE_OPPOSE_ARTICLE,
    SAMPLE_SUPPORT_ARTICLE,
)


def test_full_pipeline_support_article():
    article = make_article("p1", SAMPLE_SUPPORT_ARTICLE["title"], SAMPLE_SUPPORT_ARTICLE["text"])
    statements = extract_statements_from_article(article)
    assert len(statements) >= 1
    statement = statements[0]
    assert "رضایی" in statement.person_mention.normalized_person_name
    assert statement.viewpoint_category == "موافق انتقال پایتخت"
    assert statement.direct_quote  # نقل‌قول مستقیم باید یافت شود
    assert statement.direct_quote in article.cleaned_text
    assert statement.proposed_location == "سواحل مکران" or statement.proposed_location == "مکران"


def test_full_pipeline_oppose_article():
    article = make_article("p2", SAMPLE_OPPOSE_ARTICLE["title"], SAMPLE_OPPOSE_ARTICLE["text"])
    statements = extract_statements_from_article(article)
    assert len(statements) >= 1
    statement = statements[0]
    assert statement.viewpoint_category == "مخالف انتقال پایتخت"
    assert "هزینه بالای انتقال" in statement.opposing_reasons


def test_full_pipeline_decentralization_article():
    article = make_article(
        "p3", SAMPLE_DECENTRALIZATION_ARTICLE["title"], SAMPLE_DECENTRALIZATION_ARTICLE["text"]
    )
    statements = extract_statements_from_article(article)
    assert len(statements) >= 1
    assert statements[0].viewpoint_category == "تأکید بر تمرکززدایی بدون انتقال پایتخت"


def test_direct_quote_always_exists_in_source_text():
    for sample in (SAMPLE_SUPPORT_ARTICLE, SAMPLE_OPPOSE_ARTICLE, SAMPLE_DECENTRALIZATION_ARTICLE):
        article = make_article("q", sample["title"], sample["text"])
        for statement in extract_statements_from_article(article):
            if statement.direct_quote:
                assert statement.direct_quote in article.cleaned_text
