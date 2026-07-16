"""اعتبارسنجی رکوردهای نهایی برای جلوگیری از انتساب اشتباه دیدگاه به افراد.

قواعد اصلی:
* هر نقل‌قول باید عیناً (یا با تفاوت جزئی نویسه‌گذاری) در متن مقاله وجود داشته باشد.
* اگر نام فرد استخراج شده اما دیدگاهی برایش پیدا نشده، این موضوع ثبت می‌شود.
* اگر هرکدام از امتیازهای اطمینان کمتر از آستانه پیکربندی‌شده باشد،
  ``needs_manual_review = True`` می‌شود و دلیل در ``review_reason`` ثبت می‌شود.
* هیچ مقدار ساختگی برای سمت/تخصص نامشخص تولید نمی‌شود؛ مقدار «نامشخص» باقی می‌ماند.
"""
from __future__ import annotations

from config import ConfidenceThresholds
from models import Statement
from processing.normalizer import normalize_whitespace
from utils.logging_setup import get_logger

logger = get_logger("validator")


def quote_exists_in_text(quote: str, full_text: str) -> bool:
    """بررسی می‌کند نقل‌قول مستقیم عیناً (پس از نرمال‌سازی فاصله‌ها) در متن مبدا وجود دارد."""
    if not quote:
        return False
    normalized_quote = normalize_whitespace(quote).strip("«»\"'” “ ")
    normalized_text = normalize_whitespace(full_text)
    return normalized_quote in normalized_text if normalized_quote else False


def validate_statement(statement: Statement, thresholds: ConfidenceThresholds) -> Statement:
    """یک Statement را اعتبارسنجی کرده و پرچم‌های بازبینی انسانی را تنظیم می‌کند."""
    reasons: list[str] = []

    if statement.direct_quote:
        if not quote_exists_in_text(statement.direct_quote, statement.article.cleaned_text):
            reasons.append("نقل‌قول مستقیم عیناً در متن منبع یافت نشد")
            statement.quote_attribution_confidence = min(
                statement.quote_attribution_confidence, 0.3
            )

    if statement.person_mention.person_confidence < thresholds.person_confidence:
        reasons.append(
            f"اطمینان تشخیص نام فرد پایین است ({statement.person_mention.person_confidence:.2f})"
        )

    if statement.person_mention.expertise_confidence < thresholds.expertise_confidence:
        reasons.append(
            f"اطمینان تشخیص تخصص/سمت پایین است ({statement.person_mention.expertise_confidence:.2f})"
        )

    if statement.viewpoint_confidence < thresholds.viewpoint_confidence:
        reasons.append(
            f"اطمینان طبقه‌بندی دیدگاه پایین است ({statement.viewpoint_confidence:.2f})"
        )

    if statement.quote_attribution_confidence < thresholds.quote_attribution_confidence:
        reasons.append(
            f"اطمینان انتساب نقل‌قول پایین است ({statement.quote_attribution_confidence:.2f})"
        )

    if statement.viewpoint_category == "نامشخص":
        reasons.append("نام فرد شناسایی شد اما دیدگاه مشخصی استخراج نشد")

    if statement.person_mention.expertise == "نامشخص":
        reasons.append("تخصص/سمت فرد در متن مقاله مشخص نبود (حدس زده نشده است)")

    statement.needs_manual_review = len(reasons) > 0
    statement.review_reason = reasons
    return statement


def validate_all(statements: list[Statement], thresholds: ConfidenceThresholds) -> list[Statement]:
    """اعتبارسنجی را روی فهرستی از Statement اجرا می‌کند."""
    validated = [validate_statement(s, thresholds) for s in statements]
    flagged = sum(1 for s in validated if s.needs_manual_review)
    logger.info("اعتبارسنجی: %d رکورد، %d مورد نیازمند بازبینی انسانی.", len(validated), flagged)
    return validated
