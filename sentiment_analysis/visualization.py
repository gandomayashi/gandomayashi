"""Word clouds and bar charts with correct Persian (RTL) rendering."""

from pathlib import Path

import arabic_reshaper
import matplotlib.pyplot as plt
from bidi.algorithm import get_display
from matplotlib import font_manager
from wordcloud import WordCloud

from config import FONT_PATH, MPL_AUTO_SHAPES_ARABIC


def shape_fa(text: str) -> str:
    """حروف فارسی را برای نمایش صحیح (به‌هم‌چسبیده و راست‌به‌چپ) در matplotlib آماده می‌کند.

    اگر ``MPL_AUTO_SHAPES_ARABIC`` در config.py برابر True باشد، یعنی خودِ
    Matplotlib روی این سیستم قبلاً حروف را می‌چسباند و راست‌به‌چپ می‌کند؛ در آن
    صورت متن خام را بدون تغییر برمی‌گردانیم تا دوبار پردازش (و برعکس شدن) نشود.
    """
    if MPL_AUTO_SHAPES_ARABIC:
        return text
    return get_display(arabic_reshaper.reshape(text))


def get_fa_font_prop() -> font_manager.FontProperties:
    if FONT_PATH.exists():
        return font_manager.FontProperties(fname=str(FONT_PATH))
    return font_manager.FontProperties()


def generate_wordcloud(freq_dict: dict, output_path, title: str) -> bool:
    """یک Word Cloud از دیکشنری {ویژگی: وزن} می‌سازد. در صورت نبود داده یا فونت، رد می‌شود."""
    output_path = Path(output_path)

    if not freq_dict:
        print(f"[هشدار] داده‌ای برای Word Cloud «{title}» وجود ندارد؛ رد شد.")
        return False

    if not FONT_PATH.exists():
        print(
            f"[هشدار] فونت فارسی در {FONT_PATH} پیدا نشد؛ Word Cloud «{title}» رد شد.\n"
            "         یک فونت فارسی (مثل Vazirmatn) دانلود و در همان مسیر قرار دهید."
        )
        return False

    reshaped_freq = {
        get_display(arabic_reshaper.reshape(word)): weight
        for word, weight in freq_dict.items()
    }

    wc = WordCloud(
        width=1400,
        height=800,
        background_color="white",
        font_path=str(FONT_PATH),
    ).generate_from_frequencies(reshaped_freq)

    font_prop = get_fa_font_prop()
    plt.figure(figsize=(14, 8))
    plt.imshow(wc, interpolation="bilinear")
    plt.axis("off")
    plt.title(shape_fa(title), fontproperties=font_prop, fontsize=18)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()

    print(f"Word Cloud ذخیره شد: {output_path}")
    return True


def _bar_chart(data, x_col: str, y_col: str, title: str, color: str, output_path, font_prop) -> None:
    if data.empty:
        print(f"[هشدار] داده‌ای برای نمودار «{title}» وجود ندارد؛ رد شد.")
        return

    labels = [shape_fa(v) for v in data[x_col]]

    plt.figure(figsize=(10, 6))
    plt.barh(labels, data[y_col], color=color)
    plt.gca().invert_yaxis()
    plt.title(shape_fa(title), fontproperties=font_prop, fontsize=16)
    plt.yticks(fontproperties=font_prop, fontsize=12)
    plt.xlabel(shape_fa("تعداد اشاره‌ها"), fontproperties=font_prop, fontsize=12)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()

    print(f"نمودار ذخیره شد: {output_path}")


def plot_top_features(summary_df, output_dir, top_n: int = 10) -> None:
    """نمودار میله‌ای Top Strengths و Top Weaknesses را از جدول خلاصه رسم می‌کند."""
    output_dir = Path(output_dir)

    if summary_df.empty:
        print("[هشدار] جدول خلاصه خالی است؛ نموداری رسم نشد.")
        return

    font_prop = get_fa_font_prop()

    strengths = (
        summary_df[summary_df["final_label"] == "نقطه قوت"]
        .sort_values("positive_count", ascending=False)
        .head(top_n)
    )
    weaknesses = (
        summary_df[summary_df["final_label"] == "نقطه ضعف"]
        .sort_values("negative_count", ascending=False)
        .head(top_n)
    )

    _bar_chart(
        strengths, "feature", "positive_count",
        title="نقاط قوت ایرلاین (Top Strengths)",
        color="#2e8b57",
        output_path=output_dir / "top_strengths.png",
        font_prop=font_prop,
    )
    _bar_chart(
        weaknesses, "feature", "negative_count",
        title="نقاط ضعف ایرلاین (Top Weaknesses)",
        color="#c0392b",
        output_path=output_dir / "top_weaknesses.png",
        font_prop=font_prop,
    )
