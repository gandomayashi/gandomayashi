"""Text preprocessing for English airline review comments.

Produces two tiers of processed text from data_cleaner's ``comment_clean``:

- a *light* cleaned/sentence-segmented version (``comment_processed``,
  ``comment_sentences``), used by sentiment models and aspect matching —
  case and sentence-level punctuation are mostly preserved because VADER
  and negation cues depend on them.
- a *heavy* tokenized/lemmatized/stopword-filtered version
  (``comment_tokens``), used only for keyword extraction and topic
  modeling (stage 7), where surface form doesn't matter as much as
  content words.
"""

from __future__ import annotations

import html
import re
import unicodedata

import nltk
import pandas as pd
from nltk.corpus import stopwords as nltk_stopwords
from nltk.corpus import wordnet
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import sent_tokenize, word_tokenize

from src.config import (
    CONTRAST_WORDS,
    INTENSIFIER_WORDS,
    NEGATION_WORDS,
    get_airline_aspects,
    get_custom_stopwords,
    setup_logging,
)

logger = setup_logging()

_URL_PATTERN = re.compile(r"https?://\S+|www\.\S+")
_EMAIL_PATTERN = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
_HTML_TAG_PATTERN = re.compile(r"<[^>]+>")
_WHITESPACE_PATTERN = re.compile(r"\s+")
_KEEP_PUNCT_PATTERN = re.compile(r"[^a-z0-9\s.,!?'\-]")
_STANDALONE_NUMBER_PATTERN = re.compile(r"\b\d+\b")

_lemmatizer = WordNetLemmatizer()
_REQUIRED_NLTK_RESOURCES = [
    ("tokenizers/punkt", "punkt"),
    ("tokenizers/punkt_tab", "punkt_tab"),
    ("corpora/stopwords", "stopwords"),
    ("corpora/wordnet", "wordnet"),
    ("corpora/omw-1.4", "omw-1.4"),
    ("taggers/averaged_perceptron_tagger_eng", "averaged_perceptron_tagger_eng"),
]


def ensure_nltk_data() -> None:
    """بسته‌های لازم NLTK را در صورت نبود دانلود می‌کند (فقط یک‌بار لازم است)."""
    for resource_path, package_name in _REQUIRED_NLTK_RESOURCES:
        try:
            nltk.data.find(resource_path)
        except LookupError:
            logger.info("در حال دانلود بسته‌ی NLTK: %s", package_name)
            try:
                nltk.download(package_name, quiet=True)
            except Exception as error:
                logger.warning("دانلود بسته‌ی NLTK «%s» شکست خورد: %s", package_name, error)


ensure_nltk_data()


def remove_html(text: str) -> str:
    return _HTML_TAG_PATTERN.sub(" ", html.unescape(text))


def remove_urls(text: str) -> str:
    return _URL_PATTERN.sub(" ", text)


def remove_emails(text: str) -> str:
    return _EMAIL_PATTERN.sub(" ", text)


def normalize_unicode(text: str) -> str:
    return unicodedata.normalize("NFKC", text)


def fix_whitespace(text: str) -> str:
    return _WHITESPACE_PATTERN.sub(" ", text).strip()


def clean_text_light(text: str) -> str:
    """پاک‌سازی سبک: HTML/URL/ایمیل حذف، یونیکد نرمال، lowercase، فاصله اصلاح.

    علائم نگارشیِ مفید برای جمله‌بندی (``. , ! ? '``) نگه داشته می‌شوند تا مدل
    احساسات (VADER/Transformer) و تطبیق جنبه دقیق کار کنند.
    """
    if not isinstance(text, str) or not text.strip():
        return ""

    text = remove_html(text)
    text = remove_urls(text)
    text = remove_emails(text)
    text = normalize_unicode(text)
    text = text.lower()
    text = _KEEP_PUNCT_PATTERN.sub(" ", text)
    text = fix_whitespace(text)
    return text


def segment_sentences(text: str) -> list[str]:
    """متن را به جمله تقسیم می‌کند (برای تحلیل جنبه‌ای در سطح جمله/clause در مرحله ۶)."""
    if not text:
        return []
    try:
        return [s.strip() for s in sent_tokenize(text) if s.strip()]
    except LookupError:
        # اگر داده‌ی NLTK به هر دلیلی در دسترس نبود، کل پایپ‌لاین متوقف نمی‌شود؛
        # به تقسیم ساده بر اساس نقطه/تعجب/سوال برمی‌گردیم.
        return [s.strip() for s in re.split(r"[.!?]+", text) if s.strip()]


def _collect_known_phrases() -> list[str]:
    """تمام عبارات چندکلمه‌ای (keywords + positive_terms + negative_terms) را از
    airline_aspects.yaml جمع می‌کند، مرتب‌شده از طولانی به کوتاه (تا هنگام
    محافظت، یک عبارت طولانی‌تر زودتر از زیرمجموعه‌ی کوتاه‌ترش تطبیق بخورد)."""
    aspects = get_airline_aspects()
    phrases: set[str] = set()

    for aspect_config in aspects.values():
        if not isinstance(aspect_config, dict):
            continue
        for key in ("keywords", "positive_terms", "negative_terms"):
            for phrase in aspect_config.get(key) or []:
                if " " in phrase or "-" in phrase:
                    phrases.add(phrase.lower())

    return sorted(phrases, key=len, reverse=True)


_known_phrases_cache: list[str] | None = None


def get_known_phrases() -> list[str]:
    global _known_phrases_cache
    if _known_phrases_cache is None:
        _known_phrases_cache = _collect_known_phrases()
    return _known_phrases_cache


def protect_known_phrases(text: str, phrases: list[str] | None = None) -> str:
    """عبارات چندکلمه‌ای شناخته‌شده (مثل «on time») را با underscore به یک
    توکن واحد تبدیل می‌کند تا حذف stopword آن‌ها را از هم نپاشد."""
    phrases = phrases if phrases is not None else get_known_phrases()
    for phrase in phrases:
        joined = phrase.replace(" ", "_").replace("-", "_")
        text = re.sub(rf"\b{re.escape(phrase)}\b", joined, text)
    return text


_CONTENT_WORD_POS_MAP = {"N": wordnet.NOUN, "V": wordnet.VERB, "J": wordnet.ADJ, "R": wordnet.ADV}


def lemmatize_tokens(tokens: list[str]) -> list[str]:
    """با کمک برچسب دستوری (POS) کلمات محتوایی (اسم/فعل/صفت/قید) را به شکل پایه
    (lemma) برمی‌گرداند. ضمیرها/حروف اضافه/ربط بدون تغییر می‌مانند تا مثل
    «us» به شکل نامفهوم «u» مخدوش نشوند (lemmatizer وردنت فقط برای کلمات
    محتوایی طراحی شده است)."""
    if not tokens:
        return []

    tagged = nltk.pos_tag(tokens)
    result = []
    for token, pos in tagged:
        wordnet_pos = _CONTENT_WORD_POS_MAP.get(pos[0])
        if wordnet_pos is None:
            result.append(token)
        else:
            result.append(_lemmatizer.lemmatize(token, wordnet_pos))
    return result


def get_stopword_set() -> set[str]:
    """stopwordهای عمومی انگلیسی را برمی‌گرداند، منهای کلمات نفی/تشدید/تضاد
    (که برای تحلیل احساس باید نگه داشته شوند)، به‌علاوه‌ی config/custom_stopwords.txt."""
    base = set(nltk_stopwords.words("english"))
    preserved = set(NEGATION_WORDS) | set(INTENSIFIER_WORDS) | set(CONTRAST_WORDS)
    base -= preserved
    base |= get_custom_stopwords()
    return base


def remove_standalone_numbers(text: str) -> str:
    """اعداد مستقل را حذف می‌کند؛ فقط در مسیر استخراج کلمات کلیدی استفاده می‌شود
    (نه در clean_text_light)، چون اعدادی مثل «۳ ساعت تاخیر» برای تحلیل احساس/جنبه معنادارند."""
    return _STANDALONE_NUMBER_PATTERN.sub(" ", text)


def tokenize_for_keywords(text: str, stopword_set: set[str] | None = None) -> list[str]:
    """متن را برای استخراج کلمات کلیدی/موضوع (مرحله ۷) آماده می‌کند: عبارات
    چندکلمه‌ای حفظ، اعداد مستقل حذف، توکن‌سازی، lemmatization، حذف stopword
    عمومی (با نگه‌داشتن نفی/تشدید/تضاد)."""
    if not text:
        return []

    stopword_set = stopword_set if stopword_set is not None else get_stopword_set()

    protected = protect_known_phrases(text)
    protected = remove_standalone_numbers(protected)

    tokens = word_tokenize(protected)
    tokens = [t for t in tokens if any(ch.isalnum() for ch in t)]
    tokens = lemmatize_tokens(tokens)
    tokens = [t for t in tokens if t not in stopword_set]

    return tokens


def preprocess_reviews(df: pd.DataFrame, text_column: str = "comment_clean") -> pd.DataFrame:
    """تمام مراحل پیش‌پردازش را روی یک دیتافریم اجرا و ستون‌های زیر را اضافه می‌کند:

    - ``comment_processed``: نسخه‌ی سبکِ پاک‌شده (lowercase، بدون HTML/URL/ایمیل)
    - ``comment_sentences``: لیست جملات (برای تحلیل جنبه‌ای در سطح جمله)
    - ``comment_tokens``: لیست توکن‌های lemmatize‌شده و بدون stopword عمومی
    """
    df = df.copy()
    if text_column not in df.columns:
        logger.warning("ستون «%s» برای پیش‌پردازش متن پیدا نشد.", text_column)
        df["comment_processed"] = ""
        df["comment_sentences"] = [[] for _ in range(len(df))]
        df["comment_tokens"] = [[] for _ in range(len(df))]
        return df

    stopword_set = get_stopword_set()
    source_text = df[text_column].fillna("").astype(str)

    df["comment_processed"] = source_text.apply(clean_text_light)
    df["comment_sentences"] = source_text.apply(segment_sentences)
    df["comment_tokens"] = df["comment_processed"].apply(lambda t: tokenize_for_keywords(t, stopword_set))

    logger.info("پیش‌پردازش متن برای %d نظر انجام شد.", len(df))
    return df


if __name__ == "__main__":
    samples = pd.DataFrame({
        "comment_clean": [
            "The cabin crew were NOT very helpful, but the seat was extremely comfortable!!! Visit http://example.com",
            "Flight was <b>delayed</b> by 3 hours, contact us at test@example.com for a refund.",
            None,
        ]
    })
    result = preprocess_reviews(samples)
    for _, row in result.iterrows():
        print("processed:", row["comment_processed"])
        print("sentences:", row["comment_sentences"])
        print("tokens:", row["comment_tokens"])
        print()
