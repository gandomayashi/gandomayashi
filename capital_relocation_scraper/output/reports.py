"""محاسبه آمار خلاصه (شیت Summary) از داده‌های نهایی."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

from models import ArticleContent, Statement


@dataclass
class SummaryReport:
    total_pages_found: int = 0
    total_pages_success: int = 0
    total_pages_failed: int = 0
    total_unique_persons: int = 0
    viewpoints_support: int = 0
    viewpoints_oppose: int = 0
    viewpoints_conditional: int = 0
    viewpoints_neutral: int = 0
    persons_by_expertise: Counter = field(default_factory=Counter)
    persons_by_position: Counter = field(default_factory=Counter)
    viewpoints_by_year: Counter = field(default_factory=Counter)
    viewpoints_by_media: Counter = field(default_factory=Counter)
    top_supporting_reasons: Counter = field(default_factory=Counter)
    top_opposing_reasons: Counter = field(default_factory=Counter)
    top_proposed_locations: Counter = field(default_factory=Counter)


def build_summary_report(statements: list[Statement], articles: list[ArticleContent]) -> SummaryReport:
    """آمار کلی پروژه را برای شیت Summary محاسبه می‌کند."""
    report = SummaryReport()
    report.total_pages_found = len(articles)
    report.total_pages_success = sum(1 for a in articles if a.extraction_status == "success")
    report.total_pages_failed = sum(1 for a in articles if a.extraction_status == "failed")

    unique_persons = {s.person_mention.normalized_person_name for s in statements}
    report.total_unique_persons = len(unique_persons)

    for statement in statements:
        category = statement.viewpoint_category
        if "موافق" in category and "مخالف" not in category and "مشروط" not in category:
            report.viewpoints_support += 1
        elif "مخالف" in category and "مشروط" not in category:
            report.viewpoints_oppose += 1
        elif "مشروط" in category:
            report.viewpoints_conditional += 1
        elif "خنثی" in category:
            report.viewpoints_neutral += 1

        if statement.person_mention.expertise:
            report.persons_by_expertise[statement.person_mention.expertise] += 1
        if statement.person_mention.position:
            report.persons_by_position[statement.person_mention.position] += 1

        year = ""
        if statement.article.publication_date_jalali:
            year = statement.article.publication_date_jalali[:4]
        elif statement.article.publication_date:
            year = statement.article.publication_date[:4]
        if year:
            report.viewpoints_by_year[year] += 1

        if statement.article.media_name:
            report.viewpoints_by_media[statement.article.media_name] += 1

        for reason in statement.supporting_reasons:
            report.top_supporting_reasons[reason] += 1
        for reason in statement.opposing_reasons:
            report.top_opposing_reasons[reason] += 1
        if statement.proposed_location:
            report.top_proposed_locations[statement.proposed_location] += 1

    return report
