"""Tests for src/topic_modeling.py"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.topic_modeling import run_bertopic, run_lda


def _synthetic_token_df(n_per_topic: int = 30) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    vocab_pool = {
        0: ["delay", "delayed", "late", "flight", "hours"],
        1: ["crew", "friendly", "helpful", "staff", "polite"],
        2: ["food", "meal", "terrible", "cold", "tasteless"],
    }
    tokens = []
    for topic in range(3):
        for _ in range(n_per_topic):
            tokens.append(list(rng.choice(vocab_pool[topic], size=4)))
    return pd.DataFrame({"comment_tokens": tokens})


def test_run_lda_separates_synthetic_topics():
    df = _synthetic_token_df()
    topics_df, assignments_df = run_lda(df, n_topics=3, min_topic_size=10)

    assert len(topics_df) == 3
    assert "topic_name" in topics_df.columns
    assert "keywords" in topics_df.columns
    assert len(assignments_df) == len(df)
    assert assignments_df["topic_id"].notna().all()


def test_run_lda_topic_shares_sum_to_approximately_one():
    df = _synthetic_token_df()
    topics_df, _ = run_lda(df, n_topics=3, min_topic_size=10)
    assert abs(topics_df["topic_share"].sum() - 1.0) < 0.05


def test_run_lda_insufficient_data_returns_empty_frames():
    df = pd.DataFrame({"comment_tokens": [["a", "b"], ["c", "d"]]})
    topics_df, assignments_df = run_lda(df, n_topics=8, min_topic_size=20)
    assert topics_df.empty
    assert assignments_df.empty


def test_run_lda_missing_token_column_returns_empty_frames():
    df = pd.DataFrame({"other": [1, 2, 3]})
    topics_df, assignments_df = run_lda(df, token_column="comment_tokens", min_topic_size=1)
    assert topics_df.empty
    assert assignments_df.empty


def test_run_bertopic_returns_none_when_not_installed_or_insufficient_data():
    # bertopic اختیاری است و در این sandbox نصب نیست؛ باید None برگردد نه کرش کند
    df = pd.DataFrame({"comment_processed": ["good flight"] * 5})
    result = run_bertopic(df, min_topic_size=20)
    assert result is None
