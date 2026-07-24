"""Topic modeling over review comments: LDA (scikit-learn, always available)
or BERTopic (optional heavy dependency: sentence-transformers/umap/hdbscan).

The method is selected via config/settings.yaml (topic_modeling.method).
BERTopic gracefully falls back to LDA if its dependencies aren't installed
or a model can't be built, logging a warning rather than crashing -- the
same pattern used for the optional Transformer sentiment path.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.decomposition import LatentDirichletAllocation
from sklearn.feature_extraction.text import CountVectorizer

from src.config import get_settings, setup_logging

logger = setup_logging()


def _documents_from_tokens(token_lists: pd.Series) -> list[str]:
    # نکته: بعد از ذخیره/بازخوانی parquet، لیست‌های پایتون به numpy.ndarray
    # تبدیل می‌شوند؛ pd.api.types.is_list_like هر دو حالت را می‌پذیرد.
    return token_lists.apply(lambda tokens: " ".join(tokens) if pd.api.types.is_list_like(tokens) else "").tolist()


def _topic_keywords(components_row: np.ndarray, vocab: np.ndarray, top_n: int = 10) -> list[str]:
    top_indices = components_row.argsort()[::-1][:top_n]
    return [vocab[i] for i in top_indices]


def run_lda(df: pd.DataFrame, token_column: str = "comment_tokens", n_topics: int = 8,
            min_topic_size: int = 20) -> tuple[pd.DataFrame, pd.DataFrame]:
    """LDA را روی توکن‌های نظرات اجرا می‌کند.

    خروجی:
        topics_df: یک ردیف به ازای هر موضوع (کلمات کلیدی، سهم موضوع، ...)
        assignments_df: موضوع غالب هر نظر (topic_id, topic_probability)
    """
    documents = _documents_from_tokens(df[token_column]) if token_column in df.columns else []
    non_empty_mask = [bool(d.strip()) for d in documents]

    if sum(non_empty_mask) < max(min_topic_size, n_topics):
        logger.warning("داده‌ی کافی برای مدل‌سازی موضوعی LDA وجود ندارد (%d سند غیرخالی).", sum(non_empty_mask))
        return pd.DataFrame(), pd.DataFrame()

    vectorizer = CountVectorizer(token_pattern=r"(?u)\b\w[\w_]*\b", min_df=2)
    valid_documents = [d for d, keep in zip(documents, non_empty_mask) if keep]
    matrix = vectorizer.fit_transform(valid_documents)
    vocab = vectorizer.get_feature_names_out()

    if matrix.shape[1] == 0:
        logger.warning("واژگان کافی برای LDA وجود ندارد.")
        return pd.DataFrame(), pd.DataFrame()

    lda = LatentDirichletAllocation(n_components=n_topics, random_state=42, learning_method="batch")
    doc_topic_matrix = lda.fit_transform(matrix)

    topics_rows = []
    total_weight = lda.components_.sum()
    for topic_id in range(n_topics):
        keywords = _topic_keywords(lda.components_[topic_id], vocab)
        topic_share = float(lda.components_[topic_id].sum() / total_weight) if total_weight else 0.0
        topics_rows.append({
            "topic_id": topic_id,
            "topic_name": ", ".join(keywords[:3]),
            "keywords": ", ".join(keywords),
            "topic_share": round(topic_share, 4),
        })
    topics_df = pd.DataFrame(topics_rows)

    dominant_topic = doc_topic_matrix.argmax(axis=1)
    dominant_prob = doc_topic_matrix.max(axis=1)

    assignments = pd.Series(index=df.index, dtype="object")
    probabilities = pd.Series(index=df.index, dtype="float64")
    valid_indices = df.index[non_empty_mask]
    assignments.loc[valid_indices] = dominant_topic
    probabilities.loc[valid_indices] = dominant_prob

    assignments_df = pd.DataFrame({
        "topic_id": assignments,
        "topic_probability": probabilities.round(3),
    })

    logger.info("مدل‌سازی موضوعی LDA با %d موضوع روی %d نظر انجام شد.", n_topics, len(valid_documents))
    return topics_df, assignments_df


def run_bertopic(df: pd.DataFrame, text_column: str = "comment_processed", min_topic_size: int = 20):
    """BERTopic را در صورت نصب‌بودن اجرا می‌کند؛ اگر نصب نبود یا شکست بخورد، None برمی‌گرداند."""
    try:
        from bertopic import BERTopic
    except ImportError:
        logger.warning("BERTopic نصب نیست؛ به LDA بازمی‌گردیم.")
        return None

    documents = df[text_column].fillna("").astype(str).tolist() if text_column in df.columns else []
    if len(documents) < min_topic_size:
        logger.warning("داده‌ی کافی برای BERTopic وجود ندارد.")
        return None

    try:
        model = BERTopic(min_topic_size=min_topic_size, calculate_probabilities=False, verbose=False)
        topics, _ = model.fit_transform(documents)
    except Exception as error:
        logger.warning("اجرای BERTopic شکست خورد (%s)؛ به LDA بازمی‌گردیم.", error)
        return None

    topic_info = model.get_topic_info()
    topics_df = topic_info.rename(columns={"Topic": "topic_id", "Count": "topic_count", "Name": "topic_name"})

    assignments_df = pd.DataFrame({"topic_id": topics}, index=df.index[: len(topics)])

    logger.info("مدل‌سازی موضوعی BERTopic روی %d نظر انجام شد.", len(documents))
    return topics_df, assignments_df


def build_topic_model(df: pd.DataFrame, token_column: str = "comment_tokens",
                       text_column: str = "comment_processed") -> tuple[pd.DataFrame, pd.DataFrame]:
    """طبق config/settings.yaml (topic_modeling.method) بین LDA و BERTopic انتخاب می‌کند."""
    settings = get_settings().get("topic_modeling", {})
    method = settings.get("method", "lda")
    min_topic_size = settings.get("minimum_topic_size", 20)

    if method == "bertopic":
        result = run_bertopic(df, text_column=text_column, min_topic_size=min_topic_size)
        if result is not None:
            return result

    return run_lda(df, token_column=token_column, min_topic_size=min_topic_size)


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    vocab_pool = {
        0: ["delay", "delayed", "late", "flight", "hours"],
        1: ["crew", "friendly", "helpful", "staff", "polite"],
        2: ["food", "meal", "terrible", "cold", "tasteless"],
    }
    tokens = []
    for _ in range(60):
        topic = rng.integers(0, 3)
        tokens.append(list(rng.choice(vocab_pool[topic], size=4)))

    df = pd.DataFrame({"comment_tokens": tokens})
    topics_df, assignments_df = run_lda(df, n_topics=3, min_topic_size=10)
    print(topics_df.to_string(index=False))
    print(assignments_df["topic_id"].value_counts())
