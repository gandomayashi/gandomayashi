"""Tests for src/visualization.py"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.visualization import _exclude_airline_name_tokens, freq_dict_from_ngram_table, generate_wordcloud


def test_exclude_airline_name_tokens_removes_matching_words():
    freq = {"emirates": 100, "friendly": 20, "crew": 15}
    result = _exclude_airline_name_tokens(freq, "Emirates")
    assert "emirates" not in result
    assert "friendly" in result
    assert "crew" in result


def test_exclude_airline_name_tokens_handles_multiword_airline_name():
    freq = {"qeshm": 50, "air": 40, "seat": 10}
    result = _exclude_airline_name_tokens(freq, "Qeshm Air")
    assert "qeshm" not in result
    assert "air" not in result
    assert "seat" in result


def test_exclude_airline_name_tokens_no_airline_name_returns_unchanged():
    freq = {"a": 1, "b": 2}
    result = _exclude_airline_name_tokens(freq, None)
    assert result == freq


def test_generate_wordcloud_creates_image_and_word_list(tmp_path):
    freq = {"friendly crew": 10, "on time": 8, "TestAir": 100}
    output_path = tmp_path / "cloud.png"

    success = generate_wordcloud(freq, output_path, title="Test", airline_name="TestAir")

    assert success is True
    assert output_path.exists()

    word_list_path = output_path.with_suffix(".words.json")
    assert word_list_path.exists()

    with open(word_list_path, encoding="utf-8") as f:
        saved_words = dict(json.load(f))
    assert "TestAir" not in saved_words
    assert "friendly crew" in saved_words


def test_generate_wordcloud_empty_frequencies_returns_false(tmp_path):
    output_path = tmp_path / "empty.png"
    success = generate_wordcloud({}, output_path)
    assert success is False
    assert not output_path.exists()


def test_freq_dict_from_ngram_table_converts_correctly():
    import pandas as pd
    df = pd.DataFrame({"ngram": ["delay", "crew"], "count": [5, 3]})
    result = freq_dict_from_ngram_table(df)
    assert result == {"delay": 5, "crew": 3}


def test_freq_dict_from_ngram_table_handles_none_and_empty():
    import pandas as pd
    assert freq_dict_from_ngram_table(None) == {}
    assert freq_dict_from_ngram_table(pd.DataFrame()) == {}
