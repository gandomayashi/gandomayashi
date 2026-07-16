"""نسخه پیشرفته (اختیاری) استخراج ساختاریافته با استفاده از مدل زبانی.

این ماژول فقط زمانی فعال می‌شود که ``llm.enabled: true`` در config.yaml باشد و
``LLM_API_KEY`` در .env تنظیم شده باشد. رفتار پیش‌فرض پروژه (روش قواعد متنی/
regex/Hazm در extraction/pipeline.py) بدون این ماژول کاملاً کار می‌کند.

قواعد ایمنی:
* متن طولانی chunk می‌شود تا از سقف توکن مدل عبور نکند.
* خروجی مدل باید JSON معتبر مطابق Pydantic schema باشد؛ در غیر این صورت رد می‌شود.
* مدل اجازه حدس‌زدن سمت/تخصص/دیدگاه ندارد (در پرامپت صراحتاً منع شده است).
* هر نقل‌قولی که عیناً در متن اصلی نباشد، حذف (blank) می‌شود.
* نتیجه هر درخواست بر اساس هش محتوای chunk کش می‌شود تا هزینه/تعداد درخواست تکراری نشود.
* تعداد کل درخواست‌های هر اجرا با ``max_requests_per_run`` محدود می‌شود.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Optional

import httpx
from pydantic import BaseModel, Field, ValidationError

from config import LLMConfig, Secrets
from models import ArticleContent, PersonMention, Statement, new_id
from processing.normalizer import normalize_person_name, normalize_whitespace
from utils.logging_setup import get_logger

logger = get_logger("llm_extractor")

SYSTEM_INSTRUCTIONS = """
شما دستیار استخراج اطلاعات ساختاریافته هستید. فقط بر اساس متن داده‌شده پاسخ بده.
هرگز سمت، تخصص، یا دیدگاه فردی را حدس نزن؛ اگر در متن مشخص نبود مقدار خالی بگذار.
نقل‌قول مستقیم باید عیناً از متن کپی شود، نه بازنویسی یا خلاصه.
خروجی باید فقط یک JSON معتبر مطابق ساختار خواسته‌شده باشد، بدون هیچ توضیح اضافی.
"""

JSON_SCHEMA_EXAMPLE = {
    "persons": [
        {
            "person_name": "",
            "person_title": "",
            "position": "",
            "organization": "",
            "expertise": "",
            "introduction_sentence": "",
            "statements": [
                {
                    "viewpoint_category": "",
                    "viewpoint_summary": "",
                    "direct_quote": "",
                    "quote_context": "",
                    "statement_type": "",
                    "supporting_reasons": [],
                    "opposing_reasons": [],
                    "conditions": [],
                    "proposed_solution": "",
                    "proposed_location": "",
                    "mentioned_risks": [],
                    "confidence": 0.0,
                }
            ],
        }
    ]
}


class LLMStatementSchema(BaseModel):
    viewpoint_category: str = ""
    viewpoint_summary: str = ""
    direct_quote: str = ""
    quote_context: str = ""
    statement_type: str = ""
    supporting_reasons: list[str] = Field(default_factory=list)
    opposing_reasons: list[str] = Field(default_factory=list)
    conditions: list[str] = Field(default_factory=list)
    proposed_solution: str = ""
    proposed_location: str = ""
    mentioned_risks: list[str] = Field(default_factory=list)
    confidence: float = 0.0


class LLMPersonSchema(BaseModel):
    person_name: str
    person_title: str = ""
    position: str = ""
    organization: str = ""
    expertise: str = ""
    introduction_sentence: str = ""
    statements: list[LLMStatementSchema] = Field(default_factory=list)


class LLMExtractionResult(BaseModel):
    persons: list[LLMPersonSchema] = Field(default_factory=list)


def chunk_text(text: str, chunk_size_chars: int) -> list[str]:
    """متن طولانی را به قطعاتی با اندازه مشخص (بر حسب کاراکتر) تقسیم می‌کند.

    برای جلوگیری از قطع‌شدن یک جمله در وسط، تقسیم در نزدیک‌ترین انتهای پاراگراف
    یا جمله انجام می‌شود.
    """
    if len(text) <= chunk_size_chars:
        return [text]

    chunks = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size_chars, len(text))
        if end < len(text):
            split_point = text.rfind("\n", start, end)
            if split_point <= start:
                split_point = text.rfind("。", start, end)
            if split_point <= start:
                split_point = text.rfind(".", start, end)
            if split_point > start:
                end = split_point + 1
        chunks.append(text[start:end])
        start = end
    return chunks


def _cache_key(chunk: str, model_name: str) -> str:
    digest = hashlib.sha256((model_name + "::" + chunk).encode("utf-8")).hexdigest()
    return digest


class LLMClient:
    """کلاینت عمومی سازگار با APIهای مدل زبانی به سبک OpenAI Chat Completions."""

    def __init__(self, secrets: Secrets, llm_config: LLMConfig, cache_dir: Path) -> None:
        self.secrets = secrets
        self.llm_config = llm_config
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._request_count = 0

    def _read_cache(self, key: str) -> Optional[dict]:
        cache_file = self.cache_dir / f"{key}.json"
        if cache_file.exists():
            try:
                return json.loads(cache_file.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                return None
        return None

    def _write_cache(self, key: str, data: dict) -> None:
        cache_file = self.cache_dir / f"{key}.json"
        cache_file.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

    def extract_from_chunk(self, chunk: str) -> Optional[LLMExtractionResult]:
        """یک قطعه متن را به مدل زبانی می‌دهد و خروجی ساختاریافته معتبر را برمی‌گرداند."""
        if not self.secrets.llm_api_key or not self.secrets.llm_api_base_url:
            logger.error("LLM_API_KEY یا LLM_API_BASE_URL تنظیم نشده است؛ استخراج با مدل زبانی ممکن نیست.")
            return None

        model_name = self.secrets.llm_model_name or "default"
        key = _cache_key(chunk, model_name)
        cached = self._read_cache(key)
        if cached is not None:
            try:
                return LLMExtractionResult.model_validate(cached)
            except ValidationError:
                pass

        if self._request_count >= self.llm_config.max_requests_per_run:
            logger.warning("سقف تعداد درخواست‌های مدل زبانی برای این اجرا ('%d') رسیده است.",
                            self.llm_config.max_requests_per_run)
            return None

        prompt = (
            SYSTEM_INSTRUCTIONS
            + "\n\nساختار JSON مورد انتظار:\n"
            + json.dumps(JSON_SCHEMA_EXAMPLE, ensure_ascii=False, indent=2)
            + "\n\nمتن برای تحلیل:\n"
            + chunk
        )

        payload = {
            "model": model_name,
            "messages": [
                {"role": "system", "content": SYSTEM_INSTRUCTIONS},
                {"role": "user", "content": prompt},
            ],
            "temperature": 0.0,
            "response_format": {"type": "json_object"},
        }
        headers = {"Authorization": f"Bearer {self.secrets.llm_api_key}"}

        try:
            response = httpx.post(
                self.secrets.llm_api_base_url, json=payload, headers=headers, timeout=60.0
            )
            response.raise_for_status()
            self._request_count += 1
        except httpx.HTTPError as exc:
            logger.error("خطا در فراخوانی API مدل زبانی: %s", exc)
            return None

        try:
            body = response.json()
            content = body["choices"][0]["message"]["content"]
            data = json.loads(content)
        except (KeyError, IndexError, json.JSONDecodeError) as exc:
            logger.error("خروجی مدل زبانی JSON معتبر نبود: %s", exc)
            return None

        try:
            result = LLMExtractionResult.model_validate(data)
        except ValidationError as exc:
            logger.error("خروجی مدل زبانی مطابق schema نبود: %s", exc)
            return None

        self._write_cache(key, data)
        return result


def _validate_quote_against_source(quote: str, source_text: str) -> str:
    """اگر نقل‌قول عیناً در متن مبدا نباشد، آن را خالی می‌کند (رد نقل‌قول جعلی/بازنویسی‌شده)."""
    if not quote:
        return ""
    normalized_quote = normalize_whitespace(quote).strip("«»\"'” “ ")
    normalized_source = normalize_whitespace(source_text)
    return quote if normalized_quote and normalized_quote in normalized_source else ""


def extract_statements_with_llm(
    article: ArticleContent, client: LLMClient, chunk_size_chars: int
) -> list[Statement]:
    """با استفاده از مدل زبانی، اشخاص و دیدگاه‌های آن‌ها را از یک مقاله استخراج می‌کند.

    خروجی مدل قبل از تبدیل به Statement اعتبارسنجی می‌شود: نقل‌قول‌هایی که عیناً
    در متن مقاله نباشند حذف می‌شوند تا از فرش/توهم مدل جلوگیری شود.
    """
    statements: list[Statement] = []
    chunks = chunk_text(article.cleaned_text, chunk_size_chars)

    for chunk in chunks:
        result = client.extract_from_chunk(chunk)
        if result is None:
            continue

        for person_data in result.persons:
            normalized_name, title_prefix = normalize_person_name(person_data.person_name)
            if not normalized_name:
                continue

            person = PersonMention(
                person_name=person_data.person_name,
                normalized_person_name=normalized_name,
                article_id=article.article_id,
                source_url=article.source_url,
                title_prefix=person_data.person_title or title_prefix,
                position=person_data.position,
                organization=person_data.organization,
                expertise=person_data.expertise or "نامشخص",
                expertise_source="مدل زبانی (نیازمند بازبینی انسانی)" if person_data.expertise else "نامشخص",
                introduction_sentence=person_data.introduction_sentence,
                person_confidence=0.5,  # نتایج مدل زبانی همیشه با اطمینان متوسط علامت می‌خورند
                expertise_confidence=0.5 if person_data.expertise else 0.0,
            )

            for stmt_data in person_data.statements:
                validated_quote = _validate_quote_against_source(
                    stmt_data.direct_quote, article.cleaned_text
                )
                statement = Statement(
                    record_id=new_id("stmt_llm"),
                    person_mention=person,
                    article=article,
                    viewpoint_category=stmt_data.viewpoint_category or "نامشخص",
                    viewpoint_summary=stmt_data.viewpoint_summary,
                    direct_quote=validated_quote,
                    quote_context=stmt_data.quote_context,
                    statement_type=stmt_data.statement_type or "بدون انتساب روشن",
                    supporting_reasons=stmt_data.supporting_reasons,
                    opposing_reasons=stmt_data.opposing_reasons,
                    conditions=stmt_data.conditions,
                    proposed_solution=stmt_data.proposed_solution,
                    proposed_location=stmt_data.proposed_location,
                    mentioned_risks=stmt_data.mentioned_risks,
                    viewpoint_confidence=min(stmt_data.confidence, 0.85),
                    quote_attribution_confidence=0.8 if validated_quote else 0.3,
                    review_reason=(
                        [] if validated_quote or not stmt_data.direct_quote
                        else ["نقل‌قول مدل زبانی در متن اصلی یافت نشد و حذف شد"]
                    ),
                )
                statements.append(statement)

    return statements
