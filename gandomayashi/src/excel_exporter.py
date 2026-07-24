"""Assemble every analysis stage's output DataFrames into one multi-sheet
Excel workbook. Sheet order follows the spec; any sheet whose DataFrame is
missing or empty is written as a one-row placeholder rather than omitted,
so the workbook's structure is always predictable.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.config import setup_logging

logger = setup_logging()

# ترتیب دقیق شیت‌ها طبق مشخصات پروژه
SHEET_ORDER = [
    "Executive_Summary", "Airline_Ranking", "Rating_Summary", "Composite_Scores",
    "Market_Benchmark", "Competitive_Gaps", "Sentiment_Summary", "Aspect_Summary",
    "Strengths", "Weaknesses", "Traveller_Analysis", "Seat_Type_Analysis",
    "Monthly_Trends", "Quarterly_Trends", "Yearly_Trends", "Recent_Performance",
    "Topic_Summary", "Keywords_Positive", "Keywords_Negative", "Emerging_Issues",
    "Statistical_Tests", "Model_Importance", "Service_Consistency", "SWOT",
    "Iranian_Airline_Opportunities", "Data_Quality",
]


def export_full_report(sheets: dict[str, pd.DataFrame], output_path: str | Path) -> Path:
    """دیکشنری {نام شیت: دیتافریم} را به یک فایل اکسل چندشیتی تبدیل می‌کند.

    شیت‌هایی که در ``sheets`` نیستند یا خالی‌اند، به‌جای حذف، با یک پیام
    توضیحی جایگزین می‌شوند تا ساختار فایل همیشه قابل پیش‌بینی باشد.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    ordered_names = list(SHEET_ORDER) + [name for name in sheets if name not in SHEET_ORDER]

    with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
        for sheet_name in ordered_names:
            frame = sheets.get(sheet_name)
            if frame is None or frame.empty:
                frame = pd.DataFrame({"info": ["داده‌ای برای این شیت در این اجرا تولید نشد"]})
            frame.to_excel(writer, sheet_name=sheet_name[:31], index=False)

    logger.info("گزارش کامل اکسل ذخیره شد: %s (%d شیت)", output_path, len(ordered_names))
    return output_path


def flatten_swot_for_excel(swot_by_airline: dict[str, dict]) -> pd.DataFrame:
    """دیکشنری SWOT هر ایرلاین را به یک جدول تخت (برای شیت اکسل) تبدیل می‌کند."""
    rows = []
    for airline, swot in swot_by_airline.items():
        for category in ("strengths", "weaknesses", "opportunities", "threats"):
            for statement in swot.get(category, []):
                rows.append({"airline_name": airline, "category": category, "statement": statement})

    if not rows:
        return pd.DataFrame(columns=["airline_name", "category", "statement"])
    return pd.DataFrame(rows)


if __name__ == "__main__":
    sample_sheets = {
        "Airline_Ranking": pd.DataFrame({"airline_name": ["A", "B"], "bayesian_score": [4.2, 3.1]}),
        "Executive_Summary": pd.DataFrame({"metric": ["Total Reviews"], "value": [1000]}),
    }
    export_full_report(sample_sheets, "/tmp/test_report.xlsx")
