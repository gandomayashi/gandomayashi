"""Cross-airline benchmark: combine every airline's feature summary into one comparison report.

Usage:
    python compare_airlines.py
    python compare_airlines.py --outputs-dir outputs --output-dir outputs/comparison

پیش‌نیاز: هر ایرلاین قبلاً با main.py یا run_all.py پردازش شده باشد، به‌طوری
که outputs/<airline>/feature_sentiment_report.xlsx وجود داشته باشد.
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from visualization import get_fa_font_prop, shape_fa


def load_all_summaries(outputs_dir) -> pd.DataFrame:
    """شیت «خلاصه ویژگی‌ها» را از گزارش هر ایرلاین می‌خواند و همه را با یک
    ستون ``airline`` در یک جدول واحد ترکیب می‌کند."""
    outputs_dir = Path(outputs_dir)
    frames = []

    for report_path in sorted(outputs_dir.glob("*/feature_sentiment_report.xlsx")):
        airline_name = report_path.parent.name.replace("_", " ").strip()
        summary = pd.read_excel(report_path, sheet_name="خلاصه ویژگی‌ها")
        summary["airline"] = airline_name
        frames.append(summary)

    if not frames:
        raise FileNotFoundError(f"هیچ feature_sentiment_report.xlsx در زیرپوشه‌های «{outputs_dir}» پیدا نشد.")

    combined = pd.concat(frames, ignore_index=True)
    combined["net_score"] = (combined["strength_score"] - combined["weakness_score"]).round(3)
    return combined


def build_comparison_table(all_summaries: pd.DataFrame) -> pd.DataFrame:
    """جدول محوری: هر سطر یک ویژگی، هر ستون یک ایرلاین، مقدار = net_score."""
    return all_summaries.pivot_table(index="feature", columns="airline", values="net_score").round(3)


def build_overall_ranking(all_summaries: pd.DataFrame) -> pd.DataFrame:
    """امتیاز کلی هر ایرلاین: میانگین وزنی net_score روی همه‌ی ویژگی‌ها (وزن =
    total_mentions)، یعنی ویژگی‌هایی که بیشتر درباره‌شان صحبت شده سهم بیشتری
    در امتیاز کلی دارند."""
    weighted = all_summaries.assign(_weighted=all_summaries["net_score"] * all_summaries["total_mentions"])
    grouped = weighted.groupby("airline").agg(
        _weighted_sum=("_weighted", "sum"),
        total_mentions=("total_mentions", "sum"),
    )
    grouped["overall_score"] = (grouped["_weighted_sum"] / grouped["total_mentions"]).round(3)

    ranking = grouped.reset_index()[["airline", "overall_score", "total_mentions"]]
    ranking = ranking.sort_values("overall_score", ascending=False).reset_index(drop=True)
    ranking.insert(0, "rank", ranking.index + 1)
    return ranking


def build_best_worst_table(all_summaries: pd.DataFrame) -> pd.DataFrame:
    """برای هر ویژگی، ایرلاینی که بهترین (بیشترین net_score) و بدترین (کمترین) است."""
    rows = []
    for feature, group in all_summaries.groupby("feature"):
        best = group.loc[group["net_score"].idxmax()]
        worst = group.loc[group["net_score"].idxmin()]
        rows.append({
            "feature": feature,
            "best_airline": best["airline"],
            "best_score": round(float(best["net_score"]), 3),
            "worst_airline": worst["airline"],
            "worst_score": round(float(worst["net_score"]), 3),
        })
    return pd.DataFrame(rows)


def save_comparison_outputs(comparison_table, ranking_df, best_worst_df, output_dir) -> Path:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    excel_path = output_dir / "airlines_comparison.xlsx"
    with pd.ExcelWriter(excel_path, engine="openpyxl") as writer:
        comparison_table.to_excel(writer, sheet_name="مقایسه ویژگی‌ها")
        ranking_df.to_excel(writer, sheet_name="رتبه‌بندی کلی", index=False)
        best_worst_df.to_excel(writer, sheet_name="بهترین و بدترین", index=False)

    print(f"خروجی اکسل مقایسه‌ای ذخیره شد: {excel_path}")
    return excel_path


def plot_heatmap(comparison_table: pd.DataFrame, output_path) -> None:
    output_path = Path(output_path)
    if comparison_table.empty:
        print("[هشدار] جدول مقایسه خالی است؛ heatmap رسم نشد.")
        return

    font_prop = get_fa_font_prop()
    data = comparison_table.to_numpy(dtype=float)
    features = comparison_table.index.tolist()
    airlines = comparison_table.columns.tolist()

    fig, ax = plt.subplots(figsize=(1.6 * len(airlines) + 3, 0.6 * len(features) + 2))
    im = ax.imshow(np.ma.masked_invalid(data), cmap="RdYlGn", vmin=-1, vmax=1, aspect="auto")
    im.cmap.set_bad(color="lightgray")

    ax.set_xticks(range(len(airlines)))
    ax.set_xticklabels([shape_fa(a) for a in airlines], fontproperties=font_prop, fontsize=11, rotation=30, ha="right")
    ax.set_yticks(range(len(features)))
    ax.set_yticklabels([shape_fa(f) for f in features], fontproperties=font_prop, fontsize=11)

    for i in range(len(features)):
        for j in range(len(airlines)):
            value = data[i, j]
            text = "—" if np.isnan(value) else f"{value:.2f}"
            ax.text(j, i, text, ha="center", va="center", color="black", fontsize=9)

    ax.set_title(shape_fa("مقایسه‌ی ویژگی‌های خدمات بین ایرلاین‌ها"), fontproperties=font_prop, fontsize=14)
    fig.colorbar(im, ax=ax, shrink=0.8, label="net_score")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()

    print(f"Heatmap مقایسه‌ای ذخیره شد: {output_path}")


def plot_overall_ranking(ranking_df: pd.DataFrame, output_path) -> None:
    output_path = Path(output_path)
    if ranking_df.empty:
        print("[هشدار] جدول رتبه‌بندی خالی است؛ نموداری رسم نشد.")
        return

    font_prop = get_fa_font_prop()
    ordered = ranking_df.sort_values("overall_score")
    colors = ["#c0392b" if v < 0 else "#2e8b57" for v in ordered["overall_score"]]

    plt.figure(figsize=(9, 0.6 * len(ordered) + 2))
    plt.barh([shape_fa(a) for a in ordered["airline"]], ordered["overall_score"], color=colors)
    plt.axvline(0, color="gray", linewidth=0.8, linestyle="--")
    plt.title(shape_fa("رتبه‌بندی کلی ایرلاین‌ها بر اساس نظرات کاربران"), fontproperties=font_prop, fontsize=14)
    plt.xlabel(shape_fa("امتیاز کلی (overall_score)"), fontproperties=font_prop, fontsize=11)
    plt.yticks(fontproperties=font_prop, fontsize=11)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()

    print(f"نمودار رتبه‌بندی ذخیره شد: {output_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare feature-level sentiment across multiple airlines")
    parser.add_argument("--outputs-dir", default="outputs", help="پوشه‌ای که هر زیرپوشه‌اش خروجی یک ایرلاین است")
    parser.add_argument("--output-dir", default="outputs/comparison", help="پوشه‌ی ذخیره‌ی گزارش مقایسه‌ای")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    all_summaries = load_all_summaries(args.outputs_dir)
    comparison_table = build_comparison_table(all_summaries)
    ranking_df = build_overall_ranking(all_summaries)
    best_worst_df = build_best_worst_table(all_summaries)

    save_comparison_outputs(comparison_table, ranking_df, best_worst_df, args.output_dir)
    plot_heatmap(comparison_table, Path(args.output_dir) / "features_heatmap.png")
    plot_overall_ranking(ranking_df, Path(args.output_dir) / "overall_ranking.png")

    print("\n=== رتبه‌بندی کلی ایرلاین‌ها ===")
    print(ranking_df.to_string(index=False))
    print("\n=== بهترین/بدترین ایرلاین به تفکیک ویژگی ===")
    print(best_worst_df.to_string(index=False))


if __name__ == "__main__":
    main()
