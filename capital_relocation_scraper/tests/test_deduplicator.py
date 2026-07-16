"""تست‌های حذف تکرار مقالات و اظهارنظرها."""
from __future__ import annotations

from models import PersonMention, Statement, new_id
from processing.deduplicator import deduplicate_articles, deduplicate_statements
from tests.conftest import make_article


def test_deduplicate_articles_same_normalized_url():
    article_1 = make_article("d1", "خبر اول", "متن کامل خبر درباره انتقال پایتخت " * 20)
    article_2 = make_article(
        "d2", "خبر اول", article_1.cleaned_text,
        source_url=article_1.source_url, normalized_url=article_1.normalized_url,
    )
    kept, duplicates = deduplicate_articles([article_1, article_2])
    assert len(kept) == 1
    assert len(duplicates) == 1


def test_deduplicate_articles_different_domains_similar_text():
    shared_text = "به دلیل تراکم جمعیت تهران، انتقال پایتخت ضروری است و کارشناسان بر این موضوع تأکید دارند. " * 5
    article_1 = make_article("d3", "خبر بازنشرشده", shared_text, domain="mediaA.ir",
                              normalized_url="https://mediaa.ir/news/1")
    article_2 = make_article("d4", "خبر بازنشرشده", shared_text, domain="mediaB.ir",
                              normalized_url="https://mediab.ir/news/1")
    kept, duplicates = deduplicate_articles([article_1, article_2])
    assert len(kept) == 1
    assert len(duplicates) == 1


def _make_statement(article, person_name, quote) -> Statement:
    person = PersonMention(
        person_name=person_name, normalized_person_name=person_name,
        article_id=article.article_id, source_url=article.source_url,
    )
    return Statement(record_id=new_id("stmt"), person_mention=person, article=article, direct_quote=quote)


def test_deduplicate_statements_same_person_same_quote():
    article_1 = make_article("s1", "خبر", "متن", normalized_url="https://a.ir/1")
    article_2 = make_article("s2", "خبر", "متن", normalized_url="https://b.ir/1")
    quote = "انتقال پایتخت ضروری است"
    statement_1 = _make_statement(article_1, "علی رضایی", quote)
    statement_2 = _make_statement(article_2, "علی رضایی", quote)

    kept, duplicates = deduplicate_statements([statement_1, statement_2])
    assert len(kept) == 1
    assert len(duplicates) == 1
    assert article_2.source_url in kept[0].republished_urls
