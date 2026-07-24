"""Keyword and n-gram extraction: raw counts, TF-IDF, and a log-odds-ratio
(with an informative Dirichlet prior, after Monroe et al. 2008) for finding
words/phrases that distinguish one group (an airline, a sentiment label, an
aspect) from the rest of the market -- more stable than chi-square on the
short documents typical of review comments.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

from src.config import setup_logging

logger = setup_logging()

_TOKEN_PATTERN = r"(?u)\b\w[\w_]*\b"


def _join_tokens(token_lists: pd.Series) -> list[str]:
    """لیست توکن‌های هر نظر را به یک رشته (ورودی Vectorizer) تبدیل می‌کند.

    نکته: بعد از ذخیره/بازخوانی parquet، لیست‌های پایتون به numpy.ndarray
    تبدیل می‌شوند؛ pd.api.types.is_list_like هر دو حالت را می‌پذیرد.
    """
    return token_lists.apply(lambda tokens: " ".join(tokens) if pd.api.types.is_list_like(tokens) else "").tolist()


def top_ngrams_by_count(token_lists: pd.Series, ngram_range: tuple[int, int] = (1, 1), top_n: int = 30) -> pd.DataFrame:
    """پرتکرارترین n-gram ها را بر اساس فراوانی خام برمی‌گرداند.

    اگر هیچ سندی به‌اندازه‌ی کافی طولانی برای ngram_range درخواستی نباشد
    (مثلاً درخواست trigram از نظرات دوکلمه‌ای)، به‌جای خطا، جدول خالی برمی‌گرداند.
    """
    documents = [d for d in _join_tokens(token_lists) if d.strip()]
    if not documents:
        return pd.DataFrame(columns=["ngram", "count"])

    vectorizer = CountVectorizer(ngram_range=ngram_range, token_pattern=_TOKEN_PATTERN)
    try:
        matrix = vectorizer.fit_transform(documents)
    except ValueError:
        return pd.DataFrame(columns=["ngram", "count"])

    counts = np.asarray(matrix.sum(axis=0)).flatten()
    vocab = vectorizer.get_feature_names_out()

    result = pd.DataFrame({"ngram": vocab, "count": counts}).sort_values("count", ascending=False)
    return result.head(top_n).reset_index(drop=True)


def top_ngrams_by_tfidf(token_lists: pd.Series, ngram_range: tuple[int, int] = (1, 1), top_n: int = 30) -> pd.DataFrame:
    """میانگین امتیاز TF-IDF هر n-gram در کل مجموعه (اهمیت نسبی، نه فقط فراوانی خام)."""
    documents = [d for d in _join_tokens(token_lists) if d.strip()]
    if not documents:
        return pd.DataFrame(columns=["ngram", "avg_tfidf"])

    vectorizer = TfidfVectorizer(ngram_range=ngram_range, token_pattern=_TOKEN_PATTERN)
    try:
        matrix = vectorizer.fit_transform(documents)
    except ValueError:
        return pd.DataFrame(columns=["ngram", "avg_tfidf"])

    scores = np.asarray(matrix.mean(axis=0)).flatten()
    vocab = vectorizer.get_feature_names_out()

    result = pd.DataFrame({"ngram": vocab, "avg_tfidf": scores}).sort_values("avg_tfidf", ascending=False)
    return result.head(top_n).reset_index(drop=True)


def log_odds_ratio(group_tokens: pd.Series, rest_tokens: pd.Series, ngram_range: tuple[int, int] = (1, 1),
                    top_n: int = 30, smoothing: float = 0.5) -> pd.DataFrame:
    """عبارات متمایزکننده‌ی یک گروه (مثلاً یک ایرلاین) نسبت به بقیه‌ی بازار را
    با log-odds ratio + informative Dirichlet prior پیدا می‌کند. z-score بالاتر
    یعنی آن عبارت به‌طور معناداری در این گروه پرتکرارتر از بقیه‌ی بازار است."""
    group_docs = [d for d in _join_tokens(group_tokens) if d.strip()]
    rest_docs = [d for d in _join_tokens(rest_tokens) if d.strip()]
    all_docs = group_docs + rest_docs

    if not all_docs:
        return pd.DataFrame(columns=["ngram", "log_odds_zscore", "group_count", "rest_count"])

    vectorizer = CountVectorizer(ngram_range=ngram_range, token_pattern=_TOKEN_PATTERN)
    try:
        matrix = vectorizer.fit_transform(all_docs)
    except ValueError:
        return pd.DataFrame(columns=["ngram", "log_odds_zscore", "group_count", "rest_count"])
    vocab = vectorizer.get_feature_names_out()

    n_group = len(group_docs)
    group_counts = np.asarray(matrix[:n_group].sum(axis=0)).flatten().astype(float)
    rest_counts = np.asarray(matrix[n_group:].sum(axis=0)).flatten().astype(float)

    n_group_total = group_counts.sum()
    n_rest_total = rest_counts.sum()
    background = group_counts + rest_counts
    background_total = background.sum()

    alpha = smoothing * background / background_total * len(vocab) if background_total > 0 else np.full(len(vocab), smoothing)

    log_odds_group = np.log((group_counts + alpha) / (n_group_total - group_counts + alpha + 1e-9))
    log_odds_rest = np.log((rest_counts + alpha) / (n_rest_total - rest_counts + alpha + 1e-9))
    delta = log_odds_group - log_odds_rest
    variance = 1.0 / (group_counts + alpha + 1e-9) + 1.0 / (rest_counts + alpha + 1e-9)
    zscore = delta / np.sqrt(variance)

    result = pd.DataFrame({
        "ngram": vocab,
        "log_odds_zscore": np.round(zscore, 3),
        "group_count": group_counts.astype(int),
        "rest_count": rest_counts.astype(int),
    })
    return result.sort_values("log_odds_zscore", ascending=False).head(top_n).reset_index(drop=True)


def build_keyword_report(df: pd.DataFrame, token_column: str = "comment_tokens", top_n: int = 30) -> dict[str, pd.DataFrame]:
    """کلمات کلیدی را در سطوح مورد نیاز استخراج می‌کند: کل بازار (unigram/bigram/
    trigram)، به تفکیک احساس (مثبت/منفی/ترکیبی)، و عبارات متمایزکننده‌ی هر ایرلاین."""
    if token_column not in df.columns:
        logger.warning("ستون «%s» برای استخراج کلمات کلیدی پیدا نشد.", token_column)
        return {}

    report: dict[str, pd.DataFrame] = {
        "market_unigrams": top_ngrams_by_count(df[token_column], (1, 1), top_n),
        "market_bigrams": top_ngrams_by_count(df[token_column], (2, 2), top_n),
        "market_trigrams": top_ngrams_by_count(df[token_column], (3, 3), top_n),
    }

    if "sentiment_label" in df.columns:
        for label in ("positive", "negative", "mixed"):
            subset = df[df["sentiment_label"] == label]
            report[f"keywords_{label}"] = top_ngrams_by_count(subset[token_column], (1, 2), top_n=top_n)

    if "airline_name" in df.columns:
        distinctive_rows = []
        for airline in sorted(df["airline_name"].dropna().unique()):
            group = df.loc[df["airline_name"] == airline, token_column]
            rest = df.loc[df["airline_name"] != airline, token_column]
            distinctive = log_odds_ratio(group, rest, ngram_range=(1, 2), top_n=20)
            if not distinctive.empty:
                distinctive.insert(0, "airline_name", airline)
                distinctive_rows.append(distinctive)
        report["distinctive_by_airline"] = pd.concat(distinctive_rows, ignore_index=True) if distinctive_rows else pd.DataFrame()

    logger.info("گزارش کلمات کلیدی در %d سطح ساخته شد.", len(report))
    return report


def build_aspect_keyword_report(aspects_df: pd.DataFrame, top_n: int = 15) -> pd.DataFrame:
    """برای هر (جنبه، برچسب احساس)، پرتکرارترین کلمات بندهای مربوطه را استخراج می‌کند."""
    if aspects_df.empty or "matched_clause" not in aspects_df.columns:
        return pd.DataFrame()

    rows = []
    for (aspect, label), group in aspects_df.groupby(["aspect", "aspect_sentiment_label"]):
        tokens_series = group["matched_clause"].fillna("").astype(str).apply(str.split)
        top = top_ngrams_by_count(tokens_series, (1, 1), top_n=top_n)
        if top.empty:
            continue
        top.insert(0, "aspect", aspect)
        top.insert(1, "aspect_sentiment_label", label)
        rows.append(top)

    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


if __name__ == "__main__":
    df = pd.DataFrame({
        "airline_name": ["A"] * 4 + ["B"] * 4,
        "sentiment_label": ["positive", "positive", "negative", "negative"] * 2,
        "comment_tokens": [
            ["friendly", "crew", "comfortable", "seat"],
            ["great", "flight", "on_time"],
            ["rude", "staff", "delay"],
            ["dirty", "cabin", "cancel"],
        ] * 2,
    })
    report = build_keyword_report(df)
    for name, frame in report.items():
        print(f"\n=== {name} ===")
        print(frame.head(5).to_string(index=False))
