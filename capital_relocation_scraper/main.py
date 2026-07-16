"""نقطه ورود اصلی سامانه پژوهشی انتقال پایتخت ایران.

نمونه اجرا:
    python main.py --mode search
    python main.py --mode scrape
    python main.py --mode extract
    python main.py --mode export
    python main.py --mode all
    python main.py --mode all --max-results 100
    python main.py --mode all --start-year 1380 --end-year 1405
    python main.py --mode all --test-run
    python main.py --mode all --resume
"""
from __future__ import annotations

import argparse
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

from config import AppConfig, load_config
from extraction.pipeline import extract_statements_from_article
from models import ArticleContent, SearchResult, new_id
from processing.deduplicator import deduplicate_articles, deduplicate_statements
from processing.normalizer import normalize_url
from processing.validator import validate_all
from scraper.article_extractor import extract_article
from scraper.page_fetcher import PageFetcher
from utils.checkpoint import CheckpointStore
from utils.jalali import year_in_range
from utils.logging_setup import get_logger, setup_logging
from utils.serialization import (
    article_to_dict,
    dict_to_article,
    dict_to_search_result,
    dict_to_statement,
    search_result_to_dict,
    statement_to_dict,
)

logger = get_logger("main")


def load_queries(path: Path) -> list[str]:
    """عبارت‌های جستجو را از queries.txt می‌خواند (خطوط خالی و کامنت‌شده نادیده گرفته می‌شوند)."""
    if not path.exists():
        raise FileNotFoundError(f"فایل عبارت‌های جستجو یافت نشد: {path}")
    queries = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            queries.append(line)
    return queries


def _is_source_allowed(url: str, domain: str, sources_config) -> bool:
    """بررسی می‌کند آیا دامنه/URL بر اساس فهرست منابع مجاز/نامعتبر قابل قبول است."""
    for pattern in sources_config.blocked_url_patterns:
        if pattern in url:
            return False
    for blocked in sources_config.blocked_domains:
        if domain == blocked or domain.endswith("." + blocked):
            return False
    if sources_config.allowed_domains:
        for allowed in sources_config.allowed_domains:
            allowed = allowed.lstrip(".")
            if domain == allowed or domain.endswith("." + allowed):
                return True
        return False
    return True


def get_checkpoint(config: AppConfig, name: str) -> CheckpointStore:
    return CheckpointStore(config.resolve_path(config.run.checkpoint_dir), name)


# ---------------------------------------------------------------------------
# مرحله ۱: جستجو
# ---------------------------------------------------------------------------
def run_search(config: AppConfig, args: argparse.Namespace) -> list[SearchResult]:
    from search.search_engine import get_search_engine

    checkpoint = get_checkpoint(config, "search_results")
    if not args.resume:
        checkpoint.clear()

    queries = load_queries(config.resolve_path(config.queries.file))
    engine = get_search_engine(config)
    max_total = args.max_results or config.search.max_results_total
    per_query = config.search.results_per_query

    collected: list[SearchResult] = list(checkpoint.all_records())
    total_count = len(collected)

    for query in queries:
        if total_count >= max_total:
            break
        try:
            raw_results = engine.search(query, per_query)
        except Exception as exc:  # noqa: BLE001
            logger.error("جستجو برای عبارت '%s' با خطا مواجه شد: %s", query, exc)
            continue

        for result in raw_results:
            normalized = normalize_url(result.url)
            result.normalized_url = normalized
            if checkpoint.is_processed(normalized):
                continue
            if not _is_source_allowed(normalized, result.domain, config.sources):
                continue
            checkpoint.append(normalized, search_result_to_dict(result))
            collected.append(result)
            total_count += 1
            if total_count >= max_total:
                break

    logger.info("مرحله جستجو: %d نتیجه معتبر جمع‌آوری شد.", len(collected))
    return [dict_to_search_result(r) if isinstance(r, dict) else r for r in collected]


def _load_search_results(config: AppConfig) -> list[SearchResult]:
    checkpoint = get_checkpoint(config, "search_results")
    return [dict_to_search_result(r) for r in checkpoint.all_records()]


# ---------------------------------------------------------------------------
# مرحله ۲: دریافت و استخراج متن صفحات
# ---------------------------------------------------------------------------
def _fetch_and_extract_one(
    fetcher: PageFetcher, config: AppConfig, result: SearchResult
) -> tuple[str, ArticleContent, dict | None]:
    """یک URL را دریافت و استخراج می‌کند. خروجی: (کلید checkpoint، مقاله، رکورد خطا در صورت شکست)."""
    normalized_url = result.normalized_url or normalize_url(result.url)
    fetch_result = fetcher.fetch(result.url)

    if not fetch_result.success and config.scraper.use_playwright_fallback:
        if fetch_result.error_type in {"empty_content", "javascript_page"}:
            fetch_result = fetcher.fetch_with_playwright(result.url)

    if not fetch_result.success:
        error_record = {
            "url": result.url,
            "stage": "scrape",
            "error_type": fetch_result.error_type,
            "error_message": fetch_result.error_message,
            "retry_count": config.scraper.retry_count,
            "error_time": datetime.now().isoformat(timespec="seconds"),
        }
        empty_article = ArticleContent(
            article_id=new_id("art"), source_url=result.url, normalized_url=normalized_url,
            search_query=result.search_query, search_rank=result.rank,
            extraction_status="failed", error_message=fetch_result.error_message,
        )
        return normalized_url, empty_article, error_record

    article = extract_article(
        html=fetch_result.html,
        url=result.url,
        article_id=new_id("art"),
        search_query=result.search_query,
        search_rank=result.rank,
    )
    article.normalized_url = normalized_url
    error_record = None
    if article.extraction_status == "failed":
        error_record = {
            "url": result.url,
            "stage": "extract_text",
            "error_type": "extraction_failed",
            "error_message": article.error_message,
            "retry_count": 0,
            "error_time": datetime.now().isoformat(timespec="seconds"),
        }
    return normalized_url, article, error_record


def run_scrape(config: AppConfig, args: argparse.Namespace) -> list[ArticleContent]:
    articles_checkpoint = get_checkpoint(config, "articles")
    errors_checkpoint = get_checkpoint(config, "errors")
    if not args.resume:
        articles_checkpoint.clear()
        errors_checkpoint.clear()

    search_results = _load_search_results(config)
    limit = config.run.test_run_url_limit if args.test_run else config.scraper.max_pages
    pending = [
        r for r in search_results
        if not articles_checkpoint.is_processed(r.normalized_url or normalize_url(r.url))
    ][:limit]

    fetcher = PageFetcher(config.scraper)
    articles: list[ArticleContent] = [dict_to_article(a) for a in articles_checkpoint.all_records()]

    try:
        with ThreadPoolExecutor(max_workers=max(1, config.scraper.concurrency)) as executor:
            futures = {
                executor.submit(_fetch_and_extract_one, fetcher, config, result): result
                for result in pending
            }
            for future in as_completed(futures):
                normalized_url, article, error_record = future.result()
                articles_checkpoint.append(normalized_url, article_to_dict(article))
                articles.append(article)
                if error_record:
                    errors_checkpoint.append(f"{normalized_url}:{error_record['stage']}", error_record)
    finally:
        fetcher.close()

    logger.info("مرحله دریافت صفحات: %d مقاله پردازش شد.", len(articles))
    return articles


def _load_articles(config: AppConfig) -> list[ArticleContent]:
    checkpoint = get_checkpoint(config, "articles")
    return [dict_to_article(a) for a in checkpoint.all_records()]


def _load_errors(config: AppConfig) -> list[dict]:
    checkpoint = get_checkpoint(config, "errors")
    return [{k: v for k, v in r.items() if k != "_key"} for r in checkpoint.all_records()]


# ---------------------------------------------------------------------------
# مرحله ۳: استخراج اشخاص، تخصص و دیدگاه
# ---------------------------------------------------------------------------
def run_extract(config: AppConfig, args: argparse.Namespace):
    from models import Statement

    checkpoint = get_checkpoint(config, "statements")
    if not args.resume:
        checkpoint.clear()

    articles = _load_articles(config)
    start_year = args.start_year if args.start_year is not None else config.search.date_range.start_year
    end_year = args.end_year if args.end_year is not None else config.search.date_range.end_year
    calendar = config.search.date_range.calendar

    statements: list[Statement] = []
    for article in articles:
        if article.extraction_status != "success":
            continue
        if checkpoint.is_processed(article.article_id):
            continue
        if not year_in_range(article.publication_date, article.publication_date_jalali, start_year, end_year, calendar):
            continue

        article_statements = extract_statements_from_article(article)

        if config.llm.enabled:
            try:
                from extraction.llm_extractor import LLMClient, extract_statements_with_llm

                llm_client = LLMClient(
                    secrets=config.secrets, llm_config=config.llm,
                    cache_dir=config.resolve_path(config.llm.cache_dir),
                )
                article_statements += extract_statements_with_llm(
                    article, llm_client, config.llm.chunk_size_chars
                )
            except Exception as exc:  # noqa: BLE001
                logger.error("استخراج با مدل زبانی برای مقاله %s ناموفق بود: %s", article.article_id, exc)

        checkpoint.append(article.article_id, {"statements": [statement_to_dict(s) for s in article_statements]})
        statements.extend(article_statements)

    logger.info("مرحله استخراج: %d دیدگاه از %d مقاله استخراج شد.", len(statements), len(articles))
    return statements


def _load_statements(config: AppConfig):
    checkpoint = get_checkpoint(config, "statements")
    statements = []
    for record in checkpoint.all_records():
        for s in record.get("statements", []):
            statements.append(dict_to_statement(s))
    return statements


# ---------------------------------------------------------------------------
# مرحله ۴: حذف تکرار، اعتبارسنجی و خروجی Excel
# ---------------------------------------------------------------------------
def run_export(config: AppConfig, args: argparse.Namespace) -> Path:
    from output.excel_exporter import export_to_excel

    statements = _load_statements(config)
    articles = _load_articles(config)
    raw_search_results = _load_search_results(config)
    errors = _load_errors(config)

    _, article_duplicates = deduplicate_articles(articles)
    kept_statements, statement_duplicates = deduplicate_statements(statements)
    kept_statements = validate_all(kept_statements, config.confidence_thresholds)

    output_path = config.resolve_path(config.output.output_dir) / config.output.excel_file_name
    export_to_excel(
        output_path=output_path,
        statements=kept_statements,
        articles=articles,
        raw_search_results=raw_search_results,
        duplicate_records=article_duplicates + statement_duplicates,
        error_records=errors,
    )
    return output_path


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="سامانه پژوهشی جمع‌آوری و تحلیل دیدگاه‌های انتقال پایتخت ایران",
    )
    parser.add_argument(
        "--mode", choices=["search", "scrape", "extract", "export", "all"], required=True,
        help="مرحله‌ای که باید اجرا شود",
    )
    parser.add_argument("--max-results", type=int, default=None, help="حداکثر تعداد کل نتایج جستجو")
    parser.add_argument("--start-year", type=int, default=None, help="ابتدای بازه سال انتشار (شمسی یا میلادی طبق config)")
    parser.add_argument("--end-year", type=int, default=None, help="انتهای بازه سال انتشار")
    parser.add_argument("--test-run", action="store_true", help="اجرای آزمایشی محدود به چند URL")
    parser.add_argument("--resume", action="store_true", help="ادامه از آخرین checkpoint")
    parser.add_argument("--config", type=Path, default=None, help="مسیر فایل config.yaml جایگزین")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    config = load_config(args.config)
    setup_logging(config.resolve_path(config.run.log_dir), config.run.log_level)

    logger.info("اجرای برنامه با mode=%s", args.mode)

    try:
        if args.mode in {"search", "all"}:
            run_search(config, args)
        if args.mode in {"scrape", "all"}:
            run_scrape(config, args)
        if args.mode in {"extract", "all"}:
            run_extract(config, args)
        if args.mode in {"export", "all"}:
            output_path = run_export(config, args)
            print(f"فایل خروجی نهایی ذخیره شد: {output_path}")
    except Exception as exc:  # noqa: BLE001
        logger.exception("اجرای برنامه با خطا متوقف شد: %s", exc)
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
