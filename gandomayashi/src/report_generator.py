"""Executive HTML report: methodology, data quality, rankings, strengths/
weaknesses, trends, emerging issues, satisfaction drivers, competitive gaps,
SWOT, Iranian-airline opportunities, and limitations. Self-contained (inline
CSS, no external assets) so the single .html file can be opened or emailed
anywhere.
"""

from __future__ import annotations

from pathlib import Path

from jinja2 import Environment, BaseLoader

from src.config import setup_logging

logger = setup_logging()

_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>{{ title }}</title>
<style>
  body { font-family: -apple-system, Segoe UI, Arial, sans-serif; max-width: 1000px; margin: 40px auto; padding: 0 20px; color: #222; line-height: 1.6; }
  h1 { border-bottom: 3px solid #2e6f95; padding-bottom: 10px; }
  h2 { color: #2e6f95; margin-top: 40px; border-bottom: 1px solid #ddd; padding-bottom: 6px; }
  table { border-collapse: collapse; width: 100%; margin: 16px 0; font-size: 14px; }
  th, td { border: 1px solid #ddd; padding: 8px 10px; text-align: left; }
  th { background: #2e6f95; color: white; }
  tr:nth-child(even) { background: #f7f9fb; }
  .badge { display: inline-block; padding: 2px 10px; border-radius: 12px; font-size: 12px; font-weight: bold; }
  .badge-positive { background: #dff5e1; color: #1e7d32; }
  .badge-negative { background: #fde2e2; color: #c0392b; }
  .badge-neutral { background: #eee; color: #666; }
  ul { padding-left: 20px; }
  .limitations { background: #fff8e1; border-left: 4px solid #f5a623; padding: 12px 16px; margin-top: 30px; }
  .meta { color: #777; font-size: 13px; }
</style>
</head>
<body>

<h1>{{ title }}</h1>
<p class="meta">تولید شده در {{ generated_at }} | {{ n_reviews }} نظر از {{ n_airlines }} ایرلاین</p>

<h2>خلاصه‌ی مدیریتی</h2>
<p>{{ executive_summary }}</p>

<h2>روش‌شناسی</h2>
<p>{{ methodology }}</p>

<h2>کیفیت داده‌ها</h2>
{{ data_quality_table }}

<h2>رتبه‌بندی رقبا</h2>
{{ ranking_table }}

<h2>نقاط قوت و ضعف به تفکیک ایرلاین</h2>
{% for airline, swot in swot_by_airline.items() %}
  <h3>{{ airline }}</h3>
  <p><b>نقاط قوت:</b></p>
  <ul>{% for s in swot.strengths %}<li>{{ s }}</li>{% endfor %}</ul>
  <p><b>نقاط ضعف:</b></p>
  <ul>{% for w in swot.weaknesses %}<li>{{ w }}</li>{% endfor %}</ul>
  <p><b>فرصت‌ها:</b></p>
  <ul>{% for o in swot.opportunities %}<li>{{ o }}</li>{% endfor %}</ul>
  <p><b>تهدیدها:</b></p>
  <ul>{% for t in swot.threats %}<li>{{ t }}</li>{% endfor %}</ul>
{% endfor %}

<h2>روندها</h2>
{{ trend_table }}

<h2>موضوعات نوظهور</h2>
{{ emerging_table }}

<h2>محرک‌های رضایت</h2>
{{ driver_table }}

<h2>شکاف رقابتی</h2>
{{ gaps_table }}

<h2>فرصت‌های ایرلاین ایرانی: {{ iranian_airline }}</h2>
{{ opportunities_table }}

<div class="limitations">
<h2 style="margin-top:0;border:none;">محدودیت‌ها</h2>
<p>{{ limitations }}</p>
</div>

</body>
</html>
"""


def _df_to_html(df, empty_message: str = "داده‌ای موجود نیست.") -> str:
    if df is None or df.empty:
        return f"<p><i>{empty_message}</i></p>"
    return df.to_html(index=False, classes="report-table", border=0)


def generate_html_report(output_path: str | Path, ranking_df=None, swot_by_airline: dict | None = None,
                          trend_df=None, emerging_df=None, driver_importance_df=None, gaps_df=None,
                          opportunities_df=None, data_quality_df=None, n_reviews: int = 0, n_airlines: int = 0,
                          iranian_airline: str = "", title: str = "گزارش مدیریتی تحلیل رقبا") -> Path:
    """گزارش HTML مدیریتی را از خروجی‌های سایر ماژول‌ها می‌سازد."""
    from datetime import datetime

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    executive_summary = (
        f"این گزارش بر اساس تحلیل {n_reviews:,} نظر مسافر از {n_airlines} ایرلاین ساخته شده است. "
        "رتبه‌بندی‌ها بر اساس Bayesian weighted rating (نه میانگین ساده) محاسبه شده تا نمونه‌های کم‌حجم "
        "امتیاز کاذب بالا نگیرند. نقاط قوت/ضعف بر اساس تحلیل جنبه‌ای (Aspect-Based Sentiment) به‌همراه "
        "شواهد آماری (تعداد اشاره، معناداری آماری) استخراج شده‌اند، نه صرفاً حدس متنی."
    )

    methodology = (
        "پایپ‌لاین شامل: بارگذاری و پاک‌سازی داده، پردازش متن، تحلیل احساس کلی (VADER/Hybrid)، "
        "تحلیل احساس در سطح جنبه (ترکیب مدل + واژه‌نامه‌ی تخصصی + امتیاز عددی)، مدل‌سازی موضوعی، "
        "تحلیل روند زمانی (Mann-Kendall/Sen's slope)، آزمون‌های آماری گروهی (ANOVA/Welch/Kruskal-Wallis)، "
        "و تحلیل محرک‌های رضایت با مدل‌های یادگیری ماشین (با اعتبارسنجی متقاطع) است."
    )

    limitations = (
        "این تحلیل به کیفیت و حجم نظرات آنلاین موجود وابسته است؛ مسافرانی که نظر می‌نویسند لزوماً "
        "نماینده‌ی کل جمعیت مسافران نیستند (معمولاً تجربه‌های خیلی خوب یا خیلی بد بیشتر ثبت می‌شوند). "
        "تحلیل احساس مبتنی بر واژه‌نامه/مدل، محدودیت‌های شناخته‌شده دارد (طعنه، اصطلاحات محلی، و عبارات "
        "چندپهلو ممکن است اشتباه طبقه‌بندی شوند). نتایج آماری با نمونه‌ی کم برای هر دوره/گروه با احتیاط "
        "تفسیر شوند (به همین دلیل حداقل حجم نمونه در محاسبات رعایت شده است)."
    )

    env = Environment(loader=BaseLoader(), autoescape=False)
    template = env.from_string(_TEMPLATE)

    html = template.render(
        title=title,
        generated_at=datetime.now().strftime("%Y-%m-%d %H:%M"),
        n_reviews=n_reviews,
        n_airlines=n_airlines,
        executive_summary=executive_summary,
        methodology=methodology,
        limitations=limitations,
        data_quality_table=_df_to_html(data_quality_df),
        ranking_table=_df_to_html(ranking_df),
        swot_by_airline=swot_by_airline or {},
        trend_table=_df_to_html(trend_df),
        emerging_table=_df_to_html(emerging_df),
        driver_table=_df_to_html(driver_importance_df),
        gaps_table=_df_to_html(gaps_df),
        opportunities_table=_df_to_html(opportunities_df),
        iranian_airline=iranian_airline or "-",
    )

    output_path.write_text(html, encoding="utf-8")
    logger.info("گزارش HTML مدیریتی ذخیره شد: %s", output_path)
    return output_path


if __name__ == "__main__":
    import pandas as pd

    generate_html_report(
        "/tmp/test_report.html",
        ranking_df=pd.DataFrame({"airline_name": ["A", "B"], "bayesian_score": [4.2, 3.1]}),
        swot_by_airline={"A": {"strengths": ["seat_comfort: 0.4"], "weaknesses": [], "opportunities": [], "threats": []}},
        n_reviews=1000,
        n_airlines=2,
        iranian_airline="Iran Air",
    )
    print("wrote /tmp/test_report.html")
