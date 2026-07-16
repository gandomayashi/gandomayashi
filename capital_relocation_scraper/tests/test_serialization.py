"""تست‌های سریالایز/دیسریالایز checkpoint (باید فیلد داخلی _key حذف شود)."""
from __future__ import annotations

from pathlib import Path

from models import SearchResult
from tests.conftest import make_article
from utils.checkpoint import CheckpointStore
from utils.serialization import (
    article_to_dict,
    dict_to_article,
    dict_to_search_result,
    search_result_to_dict,
)


def test_search_result_roundtrip_through_checkpoint(tmp_path: Path):
    store = CheckpointStore(tmp_path, "search_results")
    result = SearchResult(
        search_query="انتقال پایتخت ایران", title="خبر", url="https://example.com/1",
        snippet="متن", rank=1, domain="example.com", search_date="2026-01-01",
        search_engine="url_list", normalized_url="https://example.com/1",
    )
    store.append(result.normalized_url, search_result_to_dict(result))

    reloaded = [dict_to_search_result(r) for r in store.all_records()]
    assert len(reloaded) == 1
    assert reloaded[0].url == result.url


def test_article_roundtrip_through_checkpoint(tmp_path: Path):
    store = CheckpointStore(tmp_path, "articles")
    article = make_article("art1", "عنوان", "متن نمونه")
    store.append(article.normalized_url, article_to_dict(article))

    reloaded = [dict_to_article(a) for a in store.all_records()]
    assert len(reloaded) == 1
    assert reloaded[0].article_id == "art1"
