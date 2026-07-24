"""Chart and word cloud generation. English text only (unlike a prior Persian
project in this workspace), so no RTL/reshaping concerns here -- wordcloud's
default rendering is sufficient.

Per spec: white background, >=300 DPI, standard file names, the airline's own
name excluded from its word clouds (it would otherwise dominate trivially),
and the word list saved alongside each image for auditability.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import matplotlib.pyplot as plt
from wordcloud import WordCloud

from src.config import get_settings, setup_logging

logger = setup_logging()

_DEFAULT_DPI = 300


def _get_dpi() -> int:
    return get_settings().get("visualization", {}).get("dpi", _DEFAULT_DPI)


def _exclude_airline_name_tokens(freq_dict: dict[str, float], airline_name: str | None) -> dict[str, float]:
    """اگر یک کلمه (یا بخشی از آن) دقیقاً نام ایرلاین باشد، از فرکانس‌ها حذف می‌شود
    تا نام ایرلاین به‌خاطر تکرار زیاد در متن، بر ابر کلمات مسلط نشود."""
    if not airline_name:
        return freq_dict

    name_tokens = {t.lower() for t in re.findall(r"[a-zA-Z]+", airline_name)}
    if not name_tokens:
        return freq_dict

    return {word: freq for word, freq in freq_dict.items() if word.lower() not in name_tokens}


def generate_wordcloud(freq_dict: dict[str, float], output_path: str | Path, title: str = "",
                        airline_name: str | None = None, max_words: int = 100) -> bool:
    """یک Word Cloud از دیکشنری {کلمه/عبارت: وزن} می‌سازد و فهرست کلمات
    استفاده‌شده را در یک فایل JSON کنار تصویر ذخیره می‌کند."""
    output_path = Path(output_path)

    freq_dict = _exclude_airline_name_tokens(freq_dict, airline_name)
    freq_dict = {k: v for k, v in freq_dict.items() if v > 0}

    if not freq_dict:
        logger.warning("داده‌ای برای Word Cloud «%s» وجود ندارد؛ رد شد.", title or output_path.stem)
        return False

    output_path.parent.mkdir(parents=True, exist_ok=True)

    wc = WordCloud(
        width=1600,
        height=900,
        background_color="white",
        max_words=max_words,
        collocations=True,  # حفظ عبارات دوکلمه‌ای پرتکرار (مثل "on time")
    ).generate_from_frequencies(freq_dict)

    plt.figure(figsize=(16, 9))
    plt.imshow(wc, interpolation="bilinear")
    plt.axis("off")
    if title:
        plt.title(title, fontsize=18)
    plt.tight_layout()
    plt.savefig(output_path, dpi=_get_dpi())
    plt.close()

    word_list_path = output_path.with_suffix(".words.json")
    with open(word_list_path, "w", encoding="utf-8") as f:
        json.dump(sorted(freq_dict.items(), key=lambda kv: kv[1], reverse=True), f, ensure_ascii=False, indent=2)

    logger.info("Word Cloud ذخیره شد: %s (فهرست کلمات: %s)", output_path, word_list_path)
    return True


def freq_dict_from_ngram_table(ngram_df, ngram_column: str = "ngram", weight_column: str = "count") -> dict[str, float]:
    """جدول n-gram (خروجی keyword_analysis.py) را به دیکشنری {عبارت: وزن} برای Word Cloud تبدیل می‌کند."""
    if ngram_df is None or ngram_df.empty:
        return {}
    return dict(zip(ngram_df[ngram_column], ngram_df[weight_column]))


def plot_bar_chart(labels: list[str], values: list[float], title: str, output_path: str | Path,
                    color: str = "#2e6f95", xlabel: str = "") -> None:
    """یک نمودار میله‌ای افقی ساده (برای رتبه‌بندی، فراوانی جنبه‌ها، و مانند آن)."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(10, max(4, 0.4 * len(labels))))
    plt.barh(labels, values, color=color)
    plt.gca().invert_yaxis()
    plt.title(title, fontsize=15)
    if xlabel:
        plt.xlabel(xlabel)
    plt.tight_layout()
    plt.savefig(output_path, dpi=_get_dpi())
    plt.close()

    logger.info("نمودار میله‌ای ذخیره شد: %s", output_path)


if __name__ == "__main__":
    sample_freq = {
        "friendly crew": 20,
        "on time": 15,
        "comfortable seat": 12,
        "delicious food": 8,
        "TestAir": 50,  # باید حذف شود چون نام ایرلاین است
    }
    generate_wordcloud(sample_freq, "/tmp/test_wordcloud.png", title="Test Word Cloud", airline_name="TestAir")
