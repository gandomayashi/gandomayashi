"""استخراج تخصص، سمت و سازمان وابسته هر فرد از متن همان مقاله.

تخصص هرگز حدس زده نمی‌شود؛ اگر در متن یافت نشود مقدار «نامشخص» ثبت می‌شود.
ستون ``expertise_source`` مشخص می‌کند تخصص از کدام بخش متن استخراج شده است.
"""
from __future__ import annotations

import re

from extraction.lexicons import EXPERTISE_KEYWORDS
from models import ArticleContent, PersonMention
from utils.logging_setup import get_logger

logger = get_logger("expertise_extractor")

_ORGANIZATION_PATTERN = re.compile(
    r"(دانشگاه\s+[؀-ۿ‌]+(?:\s+[؀-ۿ‌]+){0,3}"
    r"|سازمان\s+[؀-ۿ‌]+(?:\s+[؀-ۿ‌]+){0,3}"
    r"|وزارت\s+[؀-ۿ‌]+(?:\s+[؀-ۿ‌]+){0,3}"
    r"|شهرداری\s+[؀-ۿ‌]+"
    r"|مرکز پژوهش‌های مجلس"
    r"|شورای شهر\s+[؀-ۿ‌]+)"
)


def _find_expertise_in_text(text: str) -> str:
    for expertise, keywords in EXPERTISE_KEYWORDS.items():
        for keyword in keywords:
            if keyword in text:
                return expertise
    return ""


def _find_organization(text: str) -> str:
    match = _ORGANIZATION_PATTERN.search(text)
    return match.group(0).strip() if match else ""


def enrich_person_expertise(person: PersonMention, article: ArticleContent) -> PersonMention:
    """تخصص/سازمان فرد را از جمله معرفی و در صورت نبود، از کل متن مقاله استخراج می‌کند."""
    expertise = _find_expertise_in_text(person.introduction_sentence)
    if expertise:
        person.expertise = expertise
        person.expertise_source = (
            "عنوان فرد در نقل‌قول" if person.position else "متن همان مقاله"
        )
        person.expertise_confidence = 0.8
    else:
        # جست‌وجو در کل متن مقاله (مثلاً بیوگرافی که در پاراگراف دیگری آمده)
        expertise = _find_expertise_in_text(article.cleaned_text)
        if expertise:
            person.expertise = expertise
            person.expertise_source = "بیوگرافی موجود در مقاله"
            person.expertise_confidence = 0.55
        else:
            person.expertise = "نامشخص"
            person.expertise_source = "نامشخص"
            person.expertise_confidence = 0.0

    if not person.organization:
        organization = _find_organization(person.introduction_sentence) or _find_organization(
            article.cleaned_text
        )
        person.organization = organization

    if not person.activity_domain and person.expertise != "نامشخص":
        person.activity_domain = person.expertise

    return person
