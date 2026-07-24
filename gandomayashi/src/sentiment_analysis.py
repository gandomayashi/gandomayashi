"""Overall (whole-review) sentiment analysis: VADER, Transformer, or Hybrid.

The method is selected via config/settings.yaml (sentiment.method). VADER is
always available (pure lexicon, no download). The Transformer path is lazy
(loaded once, on first use) and degrades gracefully to VADER-only if
transformers/torch aren't installed or the model can't be downloaded --
this is expected on machines without the optional heavy dependencies from
requirements-optional.txt.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

from src.config import CONTRAST_WORDS, get_settings, setup_logging

logger = setup_logging()

_vader_analyzer = SentimentIntensityAnalyzer()

_transformer_pipeline = None
_transformer_load_attempted = False


def _get_transformer_pipeline():
    """مدل Transformer را فقط یک‌بار بارگذاری می‌کند (lazy loading، طبق نیازمندی ۱۶)."""
    global _transformer_pipeline, _transformer_load_attempted
    if _transformer_load_attempted:
        return _transformer_pipeline

    _transformer_load_attempted = True
    settings = get_settings().get("sentiment", {})
    model_name = settings.get("transformer_model") or "distilbert-base-uncased-finetuned-sst-2-english"

    try:
        import torch
        from transformers import pipeline as hf_pipeline

        device = 0 if torch.cuda.is_available() else -1
        _transformer_pipeline = hf_pipeline("sentiment-analysis", model=model_name, device=device, truncation=True)
        logger.info("مدل Transformer «%s» بارگذاری شد (device=%s).", model_name, "GPU" if device == 0 else "CPU")
    except Exception as error:
        logger.warning("بارگذاری مدل Transformer ممکن نشد (%s)؛ به VADER بازمی‌گردیم.", error)
        _transformer_pipeline = None

    return _transformer_pipeline


def score_with_vader(text: str) -> float:
    """امتیاز compound وریدر (بین ۱- تا ۱) را برمی‌گرداند."""
    if not text:
        return 0.0
    return _vader_analyzer.polarity_scores(text)["compound"]


def score_batch_with_transformer(texts: list[str], batch_size: int = 32) -> list[tuple[float, float]]:
    """برای هر متن (امتیاز بین ۱- تا ۱، اطمینان بین ۰ تا ۱) را با مدل Transformer برمی‌گرداند.

    اگر مدل در دسترس نباشد، برای همه‌ی متن‌ها (NaN, NaN) برمی‌گردد.
    """
    pipeline_obj = _get_transformer_pipeline()
    if pipeline_obj is None:
        return [(np.nan, np.nan)] * len(texts)

    results: list[tuple[float, float]] = []
    for start in range(0, len(texts), batch_size):
        batch = [t if t else "." for t in texts[start:start + batch_size]]
        predictions = pipeline_obj(batch, truncation=True)
        for pred in predictions:
            label = pred["label"].upper()
            score = float(pred["score"])
            signed_score = score if "POS" in label else -score
            results.append((round(signed_score, 3), round(score, 3)))

    return results


def label_from_score(score: float, positive_threshold: float, negative_threshold: float) -> str:
    if pd.isna(score):
        return "neutral"
    if score >= positive_threshold:
        return "positive"
    if score <= negative_threshold:
        return "negative"
    return "neutral"


def detect_mixed_sentiment(text: str, positive_threshold: float, negative_threshold: float,
                            contrast_words: list[str] | None = None) -> bool:
    """اگر متن حاوی کلمه‌ی تضاد (but/however/...) باشد و دو طرف آن هم‌زمان شواهد
    مثبت و منفی VADER داشته باشند، «mixed» تشخیص داده می‌شود.

    مثال: «The cabin crew were friendly, but the service was extremely slow.»
    """
    contrast_words = contrast_words if contrast_words is not None else CONTRAST_WORDS
    if not text:
        return False

    text_lower = text.lower()
    for word in contrast_words:
        idx = text_lower.find(f" {word} ")
        if idx == -1:
            continue

        first_half = text[: idx + 1]
        second_half = text[idx + len(word) + 1:]
        first_score = score_with_vader(first_half)
        second_score = score_with_vader(second_half)

        if (first_score >= positive_threshold and second_score <= negative_threshold) or (
            first_score <= negative_threshold and second_score >= positive_threshold
        ):
            return True

    return False


def analyze_sentiment(df: pd.DataFrame, text_column: str = "comment_processed") -> pd.DataFrame:
    """احساس کلی هر نظر را با روش انتخاب‌شده در settings.yaml (vader/transformer/hybrid) محاسبه می‌کند.

    ستون‌های خروجی: sentiment_score, sentiment_label, sentiment_confidence, sentiment_method.
    """
    df = df.copy()
    settings = get_settings().get("sentiment", {})
    method = settings.get("method", "hybrid")
    positive_threshold = settings.get("positive_threshold", 0.20)
    negative_threshold = settings.get("negative_threshold", -0.20)
    allow_mixed = settings.get("allow_mixed_label", True)
    batch_size = settings.get("batch_size", 32)

    if text_column not in df.columns:
        logger.warning("ستون «%s» برای تحلیل احساس پیدا نشد.", text_column)
        df["sentiment_score"] = np.nan
        df["sentiment_label"] = "neutral"
        df["sentiment_confidence"] = np.nan
        df["sentiment_method"] = method
        return df

    texts = df[text_column].fillna("").astype(str).tolist()
    vader_scores = [score_with_vader(t) for t in texts]

    used_method = method
    if method in ("transformer", "hybrid"):
        transformer_results = score_batch_with_transformer(texts, batch_size=batch_size)
        transformer_scores = [r[0] for r in transformer_results]
        transformer_confidences = [r[1] for r in transformer_results]

        if all(pd.isna(s) for s in transformer_scores):
            logger.warning("مدل Transformer در دسترس نبود؛ روش «%s» به VADER بازگشت.", method)
            used_method = "vader"
            final_scores = vader_scores
            confidences = [round(abs(s), 3) for s in vader_scores]
        elif method == "transformer":
            final_scores = [t if not pd.isna(t) else v for t, v in zip(transformer_scores, vader_scores)]
            confidences = transformer_confidences
        else:  # hybrid: طبق نیازمندی، نتیجه مدل و فرهنگ واژگان (VADER) ترکیب می‌شوند
            final_scores = [
                round(0.6 * t + 0.4 * v, 3) if not pd.isna(t) else v
                for t, v in zip(transformer_scores, vader_scores)
            ]
            confidences = [c if not pd.isna(c) else round(abs(v), 3) for c, v in zip(transformer_confidences, vader_scores)]
    else:
        final_scores = vader_scores
        confidences = [round(abs(s), 3) for s in vader_scores]

    labels = [label_from_score(s, positive_threshold, negative_threshold) for s in final_scores]

    if allow_mixed:
        mixed_flags = [detect_mixed_sentiment(t, positive_threshold, negative_threshold) for t in texts]
        labels = ["mixed" if is_mixed else label for label, is_mixed in zip(labels, mixed_flags)]

    df["sentiment_score"] = final_scores
    df["sentiment_label"] = labels
    df["sentiment_confidence"] = confidences
    df["sentiment_method"] = used_method

    logger.info("تحلیل احساس کلی برای %d نظر با روش «%s» انجام شد.", len(df), used_method)
    return df


def _expected_label_from_rating(rating: float) -> str:
    """نگاشت اولیه‌ی امتیاز عددی به برچسب احساسِ موردانتظار (۱و۲=منفی، ۳=خنثی، ۴و۵=مثبت)."""
    if pd.isna(rating):
        return "unknown"
    rounded = round(rating)
    if rounded <= 2:
        return "negative"
    if rounded == 3:
        return "neutral"
    return "positive"


def validate_sentiment_against_rating(df: pd.DataFrame, rating_column: str = "composite_score_weighted") -> pd.DataFrame:
    """احساس متن را با امتیاز عددی مقایسه و ناسازگاری‌ها را علامت می‌زند
    (نظر «mixed» به‌خودی‌خود ناسازگار حساب نمی‌شود، چون هر دو جهت را دارد)."""
    df = df.copy()
    if rating_column not in df.columns or "sentiment_label" not in df.columns:
        df["expected_label_from_rating"] = "unknown"
        df["sentiment_rating_mismatch"] = False
        return df

    df["expected_label_from_rating"] = df[rating_column].apply(_expected_label_from_rating)
    df["sentiment_rating_mismatch"] = (
        (df["sentiment_label"] != "mixed")
        & (df["expected_label_from_rating"] != "unknown")
        & (df["sentiment_label"] != df["expected_label_from_rating"])
    )

    mismatch_rate = df["sentiment_rating_mismatch"].mean() if len(df) else 0.0
    logger.info("اعتبارسنجی احساس-امتیاز: %.1f%% از نظرات ناسازگار تشخیص داده شدند.", mismatch_rate * 100)

    return df


def extract_sentiment_mismatches(df: pd.DataFrame, text_column: str = "comment_clean") -> pd.DataFrame:
    """نمونه‌های ناسازگار بین متن و امتیاز عددی را برای بازبینی دستی استخراج می‌کند
    (خروجی: outputs/sentiment_rating_mismatches.xlsx)."""
    if "sentiment_rating_mismatch" not in df.columns:
        return pd.DataFrame()

    mismatches = df[df["sentiment_rating_mismatch"]]
    columns = [
        c for c in (
            "review_id", "airline_name", text_column, "composite_score_weighted",
            "sentiment_label", "expected_label_from_rating", "sentiment_score",
        )
        if c in mismatches.columns
    ]
    return mismatches[columns].reset_index(drop=True)


if __name__ == "__main__":
    samples = pd.DataFrame({
        "comment_processed": [
            "the cabin crew were friendly but the service was extremely slow",
            "great flight on time and comfortable",
            "worst airline ever lost my baggage and rude staff",
            "i selected a window seat",
        ],
        "composite_score_weighted": [3.0, 5.0, 1.0, 3.0],
    })
    result = analyze_sentiment(samples)
    result = validate_sentiment_against_rating(result)
    print(result[["comment_processed", "sentiment_label", "sentiment_score", "sentiment_method", "sentiment_rating_mismatch"]].to_string(index=False))
