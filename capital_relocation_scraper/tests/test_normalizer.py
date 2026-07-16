"""تست‌های نرمال‌سازی URL و نام اشخاص."""
from __future__ import annotations

from processing.normalizer import normalize_person_name, normalize_url


def test_normalize_url_removes_utm_params():
    url = "https://example.com/news/article?utm_source=telegram&utm_medium=social&id=5"
    normalized = normalize_url(url)
    assert "utm_source" not in normalized
    assert "utm_medium" not in normalized
    assert "id=5" in normalized


def test_normalize_url_unifies_http_and_www():
    assert normalize_url("http://www.example.com/news/") == normalize_url("https://example.com/news")


def test_normalize_url_removes_trailing_slash():
    assert normalize_url("https://example.com/news/") == normalize_url("https://example.com/news")


def test_normalize_url_removes_fragment():
    normalized = normalize_url("https://example.com/news#comments")
    assert "#" not in normalized


def test_normalize_person_name_extracts_title_prefix():
    normalized, prefix = normalize_person_name("دکتر علی رضایی")
    assert prefix == "دکتر"
    assert "علی" in normalized and "رضایی" in normalized
    assert "دکتر" not in normalized


def test_normalize_person_name_unifies_arabic_chars():
    normalized_1, _ = normalize_person_name("علي رضايي")
    normalized_2, _ = normalize_person_name("علی رضایی")
    assert normalized_1 == normalized_2
