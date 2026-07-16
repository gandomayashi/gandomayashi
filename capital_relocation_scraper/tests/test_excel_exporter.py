"""تست‌های تولید فایل Excel نهایی."""
from __future__ import annotations

from pathlib import Path

import openpyxl

from models import PersonMention, SearchResult, Statement, new_id
from output.excel_exporter import export_to_excel
from tests.conftest import make_article


def test_export_creates_all_sheets(tmp_path: Path):
    article = make_article("e1", "خبر", "علی رضایی گفت: «انتقال پایتخت ضروری است.»")
    person = PersonMention(
        person_name="علی رضایی", normalized_person_name="علی رضایی",
        article_id="e1", source_url=article.source_url, expertise="شهرسازی",
        person_confidence=0.9, expertise_confidence=0.8,
    )
    statement = Statement(
        record_id=new_id("stmt"), person_mention=person, article=article,
        direct_quote="انتقال پایتخت ضروری است.", viewpoint_category="موافق انتقال پایتخت",
        viewpoint_confidence=0.8, quote_attribution_confidence=0.8,
    )
    search_result = SearchResult(
        search_query="انتقال پایتخت ایران", title="خبر", url=article.source_url,
        snippet="", rank=1, domain="example.com", search_date="2026-01-01", search_engine="google_cse",
    )

    output_path = tmp_path / "output.xlsx"
    export_to_excel(
        output_path=output_path,
        statements=[statement],
        articles=[article],
        raw_search_results=[search_result],
        duplicate_records=[],
        error_records=[],
    )

    assert output_path.exists()
    wb = openpyxl.load_workbook(output_path)
    expected_sheets = {
        "Viewpoints", "Persons", "Articles", "Raw_Search_Results",
        "Duplicates", "Errors", "Summary",
    }
    assert expected_sheets.issubset(set(wb.sheetnames))

    viewpoints_ws = wb["Viewpoints"]
    assert viewpoints_ws.cell(row=1, column=1).value == "record_id"
    assert viewpoints_ws.cell(row=2, column=2).value == "علی رضایی"
    assert viewpoints_ws.sheet_view.rightToLeft is True
