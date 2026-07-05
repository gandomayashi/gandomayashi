"""Time-trend analysis: how sentiment toward each feature evolves over review dates."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from visualization import get_fa_font_prop, shape_fa


def build_feature_trend_table(details_df: pd.DataFrame, freq: str = "Q") -> pd.DataFrame:
    """تعداد اشاره‌ی مثبت/منفی/خنثی به هر ویژگی را به تفکیک دوره‌ی زمانی می‌شمارد.

    ``freq`` کد فرکانس pandas برای گروه‌بندی است: ``"Q"`` فصلی (پیش‌فرض)،
    ``"M"`` ماهانه، ``"Y"`` سالانه.
    ``net_score`` معیار خلاصه‌ی هر (دوره، ویژگی) است: بین ۱- (کاملاً منفی) تا
    ۱ (کاملاً مثبت).
    """
    if "review_date" not in details_df.columns or details_df["review_date"].isna().all():
        raise ValueError("ستون تاریخ نظر در داده‌ی جزئیات وجود ندارد یا خالی است.")

    df = details_df.dropna(subset=["review_date"]).copy()
    df["period"] = pd.to_datetime(df["review_date"]).dt.to_period(freq)

    counts = (
        df.groupby(["period", "feature"])["sentiment"]
        .value_counts()
        .unstack(fill_value=0)
        .reset_index()
    )
    for sentiment in ("positive", "negative", "neutral"):
        if sentiment not in counts.columns:
            counts[sentiment] = 0

    counts = counts.rename(columns={
        "positive": "positive_count",
        "negative": "negative_count",
        "neutral": "neutral_count",
    })
    counts["total_mentions"] = counts[["positive_count", "negative_count", "neutral_count"]].sum(axis=1)
    counts["net_score"] = (
        (counts["positive_count"] - counts["negative_count"]) / counts["total_mentions"]
    ).round(3)

    counts = counts.sort_values(["feature", "period"]).reset_index(drop=True)
    counts["period"] = counts["period"].astype(str)

    ordered_columns = [
        "period", "feature", "positive_count", "negative_count",
        "neutral_count", "total_mentions", "net_score",
    ]
    return counts[ordered_columns]


def plot_feature_trends(trend_df: pd.DataFrame, output_dir, features=None, top_n: int = 6) -> None:
    """برای هر ویژگی یک نمودار خطیِ روند net_score در طول زمان، در یک شبکه‌ی مشترک رسم می‌کند."""
    output_dir = Path(output_dir)

    if trend_df.empty:
        print("[هشدار] جدول روند خالی است؛ نموداری رسم نشد.")
        return

    if features is None:
        features = (
            trend_df.groupby("feature")["total_mentions"].sum()
            .sort_values(ascending=False)
            .head(top_n)
            .index.tolist()
        )

    font_prop = get_fa_font_prop()
    cols = 2
    rows = (len(features) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(14, 4 * rows), squeeze=False)

    for idx, feature in enumerate(features):
        ax = axes[idx // cols][idx % cols]
        feature_data = trend_df[trend_df["feature"] == feature]

        ax.plot(feature_data["period"], feature_data["net_score"], marker="o", color="#2e6f95")
        ax.axhline(0, color="gray", linewidth=0.8, linestyle="--")
        ax.set_ylim(-1.05, 1.05)
        ax.set_title(shape_fa(feature), fontproperties=font_prop, fontsize=13)
        ax.tick_params(axis="x", rotation=45)
        for label in ax.get_xticklabels():
            label.set_fontproperties(font_prop)

    for idx in range(len(features), rows * cols):
        fig.delaxes(axes[idx // cols][idx % cols])

    fig.suptitle(shape_fa("روند احساس نسبت به هر ویژگی در طول زمان"), fontproperties=font_prop, fontsize=16)
    plt.tight_layout()

    output_path = output_dir / "feature_trends.png"
    plt.savefig(output_path, dpi=150)
    plt.close()

    print(f"نمودار روند زمانی ذخیره شد: {output_path}")
