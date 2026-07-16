"""تولید فایل نهایی Excel با تمام شیت‌های موردنیاز و قالب‌بندی مناسب برای زبان فارسی.

شیت‌ها: Viewpoints، Persons، Articles، Raw_Search_Results، Duplicates، Errors، Summary.
از ``openpyxl`` برای کنترل کامل قالب‌بندی (راست‌چین، فیلتر، فریز سطر عنوان،
عرض ستون، Wrap Text، رنگ سرستون، جدول Excel و لینک URL) استفاده می‌شود.
"""
from __future__ import annotations

from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.table import Table, TableStyleInfo
from openpyxl.worksheet.worksheet import Worksheet

from models import ArticleContent, SearchResult, Statement
from output.reports import build_summary_report
from processing.deduplicator import DuplicateRecord
from utils.logging_setup import get_logger

logger = get_logger("excel_exporter")

HEADER_FILL = PatternFill(start_color="1F4E78", end_color="1F4E78", fill_type="solid")
HEADER_FONT = Font(color="FFFFFF", bold=True, name="B Nazanin", size=12)
DEFAULT_FONT = Font(name="B Nazanin", size=11)
WRAP_ALIGNMENT = Alignment(wrap_text=True, vertical="top", horizontal="right", readingOrder=2)
PLAIN_ALIGNMENT = Alignment(vertical="top", horizontal="right", readingOrder=2)

VIEWPOINTS_HEADERS = [
    "record_id", "person_name", "normalized_person_name", "person_title", "current_position",
    "organization", "expertise", "education_field", "activity_domain", "expertise_source",
    "viewpoint_category", "viewpoint_summary", "direct_quote", "quote_context", "statement_type",
    "supporting_reasons", "opposing_reasons", "conditions", "proposed_solution", "proposed_location",
    "mentioned_risks", "article_title", "author_name", "publication_date", "updated_date",
    "media_name", "source_url", "original_source_url", "republished_urls", "search_query",
    "search_rank", "person_introduction_sentence", "person_confidence", "expertise_confidence",
    "viewpoint_confidence", "quote_attribution_confidence", "needs_manual_review", "review_reason",
    "extraction_date",
]

PERSONS_HEADERS = [
    "person_id", "person_name", "normalized_person_name", "common_title", "main_position",
    "organization", "expertise", "education_field", "activity_domain", "number_of_statements",
    "number_of_sources", "dominant_viewpoint", "first_statement_date", "last_statement_date",
    "profile_source_urls", "needs_manual_review",
]

ARTICLES_HEADERS = [
    "article_id", "article_title", "author", "publication_date", "media_name", "domain",
    "source_url", "original_source_url", "search_query", "search_rank", "text_length",
    "extraction_status", "extraction_method", "language", "is_duplicate", "duplicate_of",
    "error_message",
]

RAW_SEARCH_HEADERS = [
    "search_query", "title", "url", "snippet", "rank", "domain", "search_date", "search_engine",
]

DUPLICATES_HEADERS = [
    "record_type", "duplicate_url", "original_url", "reason", "similarity_score",
]

ERRORS_HEADERS = [
    "url", "stage", "error_type", "error_message", "retry_count", "error_time",
]

URL_COLUMNS_BY_SHEET = {
    "Viewpoints": {"source_url", "original_source_url"},
    "Articles": {"source_url", "original_source_url"},
    "Raw_Search_Results": {"url"},
    "Duplicates": {"duplicate_url", "original_url"},
    "Errors": {"url"},
}

WRAP_COLUMNS_BY_SHEET = {
    "Viewpoints": {
        "viewpoint_summary", "direct_quote", "quote_context", "supporting_reasons",
        "opposing_reasons", "conditions", "review_reason", "person_introduction_sentence",
        "article_title",
    },
    "Persons": {"profile_source_urls"},
    "Articles": {"article_title", "error_message"},
    "Raw_Search_Results": {"snippet", "title"},
    "Duplicates": {"reason"},
    "Errors": {"error_message"},
}


def _join_list(value: Any) -> str:
    if isinstance(value, (list, tuple, set)):
        return "|".join(str(v) for v in value if v)
    return str(value) if value is not None else ""


def _write_header(ws: Worksheet, headers: Sequence[str]) -> None:
    for col_idx, header in enumerate(headers, start=1):
        cell = ws.cell(row=1, column=col_idx, value=header)
        cell.fill = HEADER_FILL
        cell.font = HEADER_FONT
        cell.alignment = Alignment(horizontal="center", vertical="center", readingOrder=2)
    ws.freeze_panes = "A2"
    ws.sheet_view.rightToLeft = True


def _apply_column_widths(ws: Worksheet, headers: Sequence[str], wrap_columns: set[str]) -> None:
    for col_idx, header in enumerate(headers, start=1):
        letter = get_column_letter(col_idx)
        ws.column_dimensions[letter].width = 45 if header in wrap_columns else 20


def _write_rows(
    ws: Worksheet,
    headers: Sequence[str],
    rows: list[dict[str, Any]],
    url_columns: set[str],
    wrap_columns: set[str],
) -> None:
    for row_idx, row in enumerate(rows, start=2):
        for col_idx, header in enumerate(headers, start=1):
            value = row.get(header, "")
            if isinstance(value, (list, tuple, set)):
                value = _join_list(value)
            cell = ws.cell(row=row_idx, column=col_idx, value=value)
            cell.font = DEFAULT_FONT
            cell.alignment = WRAP_ALIGNMENT if header in wrap_columns else PLAIN_ALIGNMENT
            if header in url_columns and value:
                cell.hyperlink = str(value)
                cell.font = Font(name="B Nazanin", size=11, color="0563C1", underline="single")
            if header in {"publication_date", "updated_date", "extraction_date", "search_date", "error_time"} and value:
                cell.number_format = "yyyy-mm-dd"


def _add_table(ws: Worksheet, sheet_name: str, headers: Sequence[str], num_rows: int) -> None:
    if num_rows == 0:
        return
    last_col = get_column_letter(len(headers))
    table_ref = f"A1:{last_col}{num_rows + 1}"
    safe_name = f"Table_{sheet_name}"
    table = Table(displayName=safe_name, ref=table_ref)
    table.tableStyleInfo = TableStyleInfo(
        name="TableStyleMedium9", showRowStripes=True, showFirstColumn=False,
    )
    ws.add_table(table)
    ws.auto_filter.ref = table_ref


def _write_sheet(
    wb: Workbook,
    sheet_name: str,
    headers: Sequence[str],
    rows: list[dict[str, Any]],
) -> None:
    ws = wb.create_sheet(sheet_name)
    _write_header(ws, headers)
    url_columns = URL_COLUMNS_BY_SHEET.get(sheet_name, set())
    wrap_columns = WRAP_COLUMNS_BY_SHEET.get(sheet_name, set())
    _write_rows(ws, headers, rows, url_columns, wrap_columns)
    _apply_column_widths(ws, headers, wrap_columns)
    _add_table(ws, sheet_name, headers, len(rows))


def _statement_to_row(statement: Statement) -> dict[str, Any]:
    person = statement.person_mention
    article = statement.article
    return {
        "record_id": statement.record_id,
        "person_name": person.person_name,
        "normalized_person_name": person.normalized_person_name,
        "person_title": person.title_prefix,
        "current_position": person.position,
        "organization": person.organization,
        "expertise": person.expertise,
        "education_field": person.education_field,
        "activity_domain": person.activity_domain,
        "expertise_source": person.expertise_source,
        "viewpoint_category": statement.viewpoint_category,
        "viewpoint_summary": statement.viewpoint_summary,
        "direct_quote": statement.direct_quote,
        "quote_context": statement.quote_context,
        "statement_type": statement.statement_type,
        "supporting_reasons": _join_list(statement.supporting_reasons),
        "opposing_reasons": _join_list(statement.opposing_reasons),
        "conditions": _join_list(statement.conditions),
        "proposed_solution": statement.proposed_solution,
        "proposed_location": statement.proposed_location,
        "mentioned_risks": _join_list(statement.mentioned_risks),
        "article_title": article.title,
        "author_name": article.author,
        "publication_date": article.publication_date,
        "updated_date": article.updated_date,
        "media_name": article.media_name,
        "source_url": article.source_url,
        "original_source_url": article.original_source_url or article.source_url,
        "republished_urls": _join_list(statement.republished_urls),
        "search_query": article.search_query,
        "search_rank": article.search_rank,
        "person_introduction_sentence": person.introduction_sentence,
        "person_confidence": person.person_confidence,
        "expertise_confidence": person.expertise_confidence,
        "viewpoint_confidence": statement.viewpoint_confidence,
        "quote_attribution_confidence": statement.quote_attribution_confidence,
        "needs_manual_review": statement.needs_manual_review,
        "review_reason": _join_list(statement.review_reason),
        "extraction_date": statement.extraction_date,
    }


def _build_persons_rows(statements: list[Statement]) -> list[dict[str, Any]]:
    grouped: dict[str, list[Statement]] = defaultdict(list)
    for statement in statements:
        grouped[statement.person_mention.normalized_person_name].append(statement)

    rows = []
    for idx, (normalized_name, group) in enumerate(grouped.items(), start=1):
        first = group[0].person_mention
        urls = sorted({s.article.source_url for s in group})
        dates = sorted(
            s.article.publication_date for s in group if s.article.publication_date
        )
        category_counts: dict[str, int] = defaultdict(int)
        for s in group:
            category_counts[s.viewpoint_category] += 1
        dominant = max(category_counts.items(), key=lambda kv: kv[1])[0] if category_counts else "نامشخص"

        best_position = next((s.person_mention.position for s in group if s.person_mention.position), "")
        best_org = next((s.person_mention.organization for s in group if s.person_mention.organization), "")
        best_expertise = next(
            (s.person_mention.expertise for s in group if s.person_mention.expertise != "نامشخص"),
            "نامشخص",
        )

        rows.append({
            "person_id": f"person_{idx:04d}",
            "person_name": first.person_name,
            "normalized_person_name": normalized_name,
            "common_title": first.title_prefix,
            "main_position": best_position,
            "organization": best_org,
            "expertise": best_expertise,
            "education_field": first.education_field,
            "activity_domain": first.activity_domain or best_expertise,
            "number_of_statements": len(group),
            "number_of_sources": len(urls),
            "dominant_viewpoint": dominant,
            "first_statement_date": dates[0] if dates else "",
            "last_statement_date": dates[-1] if dates else "",
            "profile_source_urls": _join_list(urls),
            "needs_manual_review": any(s.needs_manual_review for s in group),
        })
    return rows


def _article_to_row(article: ArticleContent) -> dict[str, Any]:
    return {
        "article_id": article.article_id,
        "article_title": article.title,
        "author": article.author,
        "publication_date": article.publication_date,
        "media_name": article.media_name,
        "domain": article.domain,
        "source_url": article.source_url,
        "original_source_url": article.original_source_url or article.source_url,
        "search_query": article.search_query,
        "search_rank": article.search_rank,
        "text_length": article.text_length,
        "extraction_status": article.extraction_status,
        "extraction_method": article.extraction_method,
        "language": article.language,
        "is_duplicate": article.is_duplicate,
        "duplicate_of": article.duplicate_of,
        "error_message": article.error_message,
    }


def _search_result_to_row(result: SearchResult) -> dict[str, Any]:
    return {
        "search_query": result.search_query,
        "title": result.title,
        "url": result.url,
        "snippet": result.snippet,
        "rank": result.rank,
        "domain": result.domain,
        "search_date": result.search_date,
        "search_engine": result.search_engine,
    }


def _duplicate_to_row(dup: DuplicateRecord) -> dict[str, Any]:
    return {
        "record_type": dup.record_type,
        "duplicate_url": dup.duplicate_url,
        "original_url": dup.original_url,
        "reason": dup.reason,
        "similarity_score": round(dup.similarity_score, 1),
    }


def _write_summary_sheet(wb: Workbook, statements: list[Statement], articles: list[ArticleContent]) -> None:
    report = build_summary_report(statements, articles)
    ws = wb.create_sheet("Summary")
    ws.sheet_view.rightToLeft = True
    ws.column_dimensions["A"].width = 40
    ws.column_dimensions["B"].width = 60

    row = 1

    def write_title(text: str) -> None:
        nonlocal row
        cell = ws.cell(row=row, column=1, value=text)
        cell.font = Font(bold=True, size=13, name="B Nazanin", color="1F4E78")
        row += 1

    def write_kv(key: str, value: Any) -> None:
        nonlocal row
        ws.cell(row=row, column=1, value=key).font = Font(bold=True, name="B Nazanin")
        ws.cell(row=row, column=2, value=value).font = DEFAULT_FONT
        row += 1

    def write_counter(title: str, counter, top_n: int = 15) -> None:
        nonlocal row
        write_title(title)
        for key, count in counter.most_common(top_n):
            write_kv(str(key), count)
        row += 1

    write_title("گزارش آماری کلی")
    write_kv("تعداد کل صفحات پیدا‌شده", report.total_pages_found)
    write_kv("تعداد صفحات موفق", report.total_pages_success)
    write_kv("تعداد صفحات ناموفق", report.total_pages_failed)
    write_kv("تعداد افراد منحصربه‌فرد", report.total_unique_persons)
    write_kv("تعداد دیدگاه‌های موافق", report.viewpoints_support)
    write_kv("تعداد دیدگاه‌های مخالف", report.viewpoints_oppose)
    write_kv("تعداد دیدگاه‌های مشروط", report.viewpoints_conditional)
    write_kv("تعداد دیدگاه‌های خنثی", report.viewpoints_neutral)
    row += 1

    write_counter("افراد بر اساس تخصص", report.persons_by_expertise)
    write_counter("افراد بر اساس سمت", report.persons_by_position)
    write_counter("دیدگاه‌ها بر اساس سال", report.viewpoints_by_year)
    write_counter("دیدگاه‌ها بر اساس رسانه", report.viewpoints_by_media)
    write_counter("پرتکرارترین دلایل موافقت", report.top_supporting_reasons)
    write_counter("پرتکرارترین دلایل مخالفت", report.top_opposing_reasons)
    write_counter("پرتکرارترین مکان‌های پیشنهادی", report.top_proposed_locations)


def export_to_excel(
    output_path: Path,
    statements: list[Statement],
    articles: list[ArticleContent],
    raw_search_results: list[SearchResult],
    duplicate_records: list[DuplicateRecord],
    error_records: list[dict[str, Any]],
) -> Path:
    """فایل نهایی Excel را با تمام شیت‌های موردنیاز می‌سازد و در ``output_path`` ذخیره می‌کند."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    wb = Workbook()
    wb.remove(wb.active)  # حذف شیت پیش‌فرض خالی

    _write_sheet(wb, "Viewpoints", VIEWPOINTS_HEADERS, [_statement_to_row(s) for s in statements])
    _write_sheet(wb, "Persons", PERSONS_HEADERS, _build_persons_rows(statements))
    _write_sheet(wb, "Articles", ARTICLES_HEADERS, [_article_to_row(a) for a in articles])
    _write_sheet(
        wb, "Raw_Search_Results", RAW_SEARCH_HEADERS,
        [_search_result_to_row(r) for r in raw_search_results],
    )
    _write_sheet(wb, "Duplicates", DUPLICATES_HEADERS, [_duplicate_to_row(d) for d in duplicate_records])
    _write_sheet(wb, "Errors", ERRORS_HEADERS, error_records)
    _write_summary_sheet(wb, statements, articles)

    wb.save(output_path)
    logger.info("فایل Excel نهایی ذخیره شد: %s", output_path)
    return output_path
