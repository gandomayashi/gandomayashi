"""استخراج محتوای اصلی مقاله از HTML.

اولویت با ``trafilatura`` است. در صورت شکست یا نتیجه بسیار کوتاه، به‌ترتیب
``readability-lxml``، ``newspaper3k`` و در نهایت ``BeautifulSoup`` ساده امتحان
می‌شوند. منو، تبلیغات، پاورقی، نظرات کاربران و مطالب پیشنهادی توسط این
کتابخانه‌ها به‌طور خودکار حذف می‌شوند.
"""
from __future__ import annotations

import json
import re
from datetime import date
from urllib.parse import urlparse

from bs4 import BeautifulSoup

from models import ArticleContent
from scraper.text_cleaner import clean_article_text, is_mostly_persian
from utils.jalali import parse_any_date
from utils.logging_setup import get_logger

logger = get_logger("article_extractor")

try:
    import trafilatura
    from trafilatura.metadata import extract_metadata

    _HAS_TRAFILATURA = True
except ImportError:  # pragma: no cover
    _HAS_TRAFILATURA = False

try:
    from readability import Document

    _HAS_READABILITY = True
except ImportError:  # pragma: no cover
    _HAS_READABILITY = False

try:
    from newspaper import Article as NewspaperArticle

    _HAS_NEWSPAPER = True
except ImportError:  # pragma: no cover
    _HAS_NEWSPAPER = False

MIN_ACCEPTABLE_TEXT_LENGTH = 200


def _extract_json_ld(soup: BeautifulSoup) -> list[dict]:
    """داده‌های ساختاریافته JSON-LD صفحه (schema.org Article/NewsArticle و...) را استخراج می‌کند."""
    results: list[dict] = []
    for script_tag in soup.find_all("script", attrs={"type": "application/ld+json"}):
        raw = script_tag.string or script_tag.text
        if not raw:
            continue
        try:
            data = json.loads(raw)
        except (json.JSONDecodeError, TypeError):
            continue
        if isinstance(data, list):
            results.extend(item for item in data if isinstance(item, dict))
        elif isinstance(data, dict):
            results.append(data)
    return results


def _json_ld_field(json_ld: list[dict], *keys: str) -> str:
    for item in json_ld:
        for key in keys:
            value = item.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
            if isinstance(value, dict) and "name" in value:
                return str(value["name"]).strip()
            if isinstance(value, list) and value:
                first = value[0]
                if isinstance(first, str):
                    return first.strip()
                if isinstance(first, dict) and "name" in first:
                    return str(first["name"]).strip()
    return ""


def _extract_subheadings(soup: BeautifulSoup) -> list[str]:
    headings = []
    for tag in soup.find_all(["h2", "h3"]):
        text = tag.get_text(strip=True)
        if text and len(text) > 2:
            headings.append(text)
    return headings


def _extract_meta_tags(soup: BeautifulSoup) -> dict:
    metadata = {}
    for meta in soup.find_all("meta"):
        key = meta.get("property") or meta.get("name")
        content = meta.get("content")
        if key and content:
            metadata[key] = content
    return metadata


def _detect_language(soup: BeautifulSoup, text: str) -> str:
    html_tag = soup.find("html")
    if html_tag and html_tag.get("lang"):
        return html_tag["lang"]
    return "fa" if is_mostly_persian(text) else "unknown"


def _try_trafilatura(html: str, url: str) -> tuple[str, dict]:
    if not _HAS_TRAFILATURA:
        return "", {}
    extracted = trafilatura.extract(
        html, url=url, include_comments=False, include_tables=False,
        favor_precision=True, output_format="txt",
    )
    if not extracted:
        return "", {}
    meta = extract_metadata(html, default_url=url)
    meta_dict = {}
    if meta:
        meta_dict = {
            "title": meta.title or "",
            "author": meta.author or "",
            "date": meta.date or "",
            "sitename": meta.sitename or "",
            "description": meta.description or "",
        }
    return extracted, meta_dict


def _try_readability(html: str) -> tuple[str, str]:
    if not _HAS_READABILITY:
        return "", ""
    doc = Document(html)
    title = doc.short_title()
    summary_html = doc.summary()
    soup = BeautifulSoup(summary_html, "lxml")
    text = soup.get_text(separator="\n", strip=True)
    return text, title


def _try_newspaper(html: str, url: str) -> tuple[str, dict]:
    if not _HAS_NEWSPAPER:
        return "", {}
    article = NewspaperArticle(url, language="fa")
    article.download(input_html=html)
    article.parse()
    meta_dict = {
        "title": article.title or "",
        "author": ", ".join(article.authors) if article.authors else "",
        "date": article.publish_date.isoformat() if article.publish_date else "",
    }
    return article.text or "", meta_dict


def _try_beautifulsoup(html: str) -> tuple[str, str]:
    soup = BeautifulSoup(html, "lxml")
    for tag in soup(["script", "style", "nav", "footer", "header", "aside", "form"]):
        tag.decompose()
    title_tag = soup.find("title")
    title = title_tag.get_text(strip=True) if title_tag else ""
    body = soup.find("article") or soup.find("main") or soup.body or soup
    text = body.get_text(separator="\n", strip=True)
    return text, title


def extract_article(
    html: str,
    url: str,
    article_id: str,
    search_query: str,
    search_rank: int,
    extraction_engine_order: list[str] | None = None,
) -> ArticleContent:
    """محتوای مقاله را با روش ترجیحی و در صورت شکست، روش‌های جایگزین استخراج می‌کند."""
    domain = urlparse(url).netloc.lower().lstrip("www.")
    article = ArticleContent(
        article_id=article_id,
        source_url=url,
        normalized_url=url,
        search_query=search_query,
        search_rank=search_rank,
        domain=domain,
    )

    soup = BeautifulSoup(html, "lxml")
    article.json_ld = _extract_json_ld(soup)
    article.subheadings = _extract_subheadings(soup)
    article.metadata = _extract_meta_tags(soup)

    order = extraction_engine_order or ["trafilatura", "readability", "newspaper3k", "beautifulsoup"]
    text = ""
    title = ""
    meta: dict = {}
    used_method = ""

    for method in order:
        try:
            if method == "trafilatura":
                text, meta = _try_trafilatura(html, url)
                title = meta.get("title", "")
            elif method == "readability":
                text, title = _try_readability(html)
            elif method == "newspaper3k":
                text, meta = _try_newspaper(html, url)
                title = meta.get("title", "")
            elif method == "beautifulsoup":
                text, title = _try_beautifulsoup(html)
            else:
                continue
        except Exception as exc:  # noqa: BLE001
            logger.warning("روش استخراج '%s' برای %s با خطا مواجه شد: %s", method, url, exc)
            text = ""

        if text and len(text.strip()) >= MIN_ACCEPTABLE_TEXT_LENGTH:
            used_method = method
            break

    if not text:
        article.extraction_status = "failed"
        article.error_message = "هیچ‌کدام از روش‌های استخراج متن قابل قبولی تولید نکردند"
        return article

    cleaned = clean_article_text(text)

    article.title = title or _json_ld_field(article.json_ld, "headline", "name") or article.metadata.get("og:title", "")
    article.full_text = text
    article.cleaned_text = cleaned
    article.text_length = len(cleaned)
    article.extraction_method = used_method
    article.author = (
        meta.get("author")
        or _json_ld_field(article.json_ld, "author")
        or article.metadata.get("author", "")
    )

    raw_date = (
        meta.get("date")
        or _json_ld_field(article.json_ld, "datePublished")
        or article.metadata.get("article:published_time", "")
    )
    gregorian, jalali = parse_any_date(raw_date)
    article.publication_date = gregorian or raw_date
    article.publication_date_jalali = jalali or ""

    raw_updated = (
        _json_ld_field(article.json_ld, "dateModified")
        or article.metadata.get("article:modified_time", "")
    )
    article.updated_date = raw_updated

    article.media_name = (
        meta.get("sitename")
        or _json_ld_field(article.json_ld, "publisher")
        or article.metadata.get("og:site_name", "")
        or domain
    )
    article.language = _detect_language(soup, cleaned)

    if not is_mostly_persian(cleaned):
        article.extraction_status = "failed"
        article.error_message = "متن استخراج‌شده عمدتاً فارسی نیست"
        return article

    article.extraction_status = "success"
    return article
