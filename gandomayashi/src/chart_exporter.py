"""Static chart export: every analysis output rendered to standalone PNG (and
optionally SVG/PDF) files under outputs/figures/<category>/, per the project
spec. There is no dashboard and no interactive HTML output here -- every
function in this module renders one matplotlib figure, saves it, and closes
it immediately to free memory, exactly as required for a large batch export.

Charts are organized into one function per category (data quality,
descriptive/ratings, rankings, sentiment, aspects, strengths/weaknesses,
traveller type, seat type, time trends, topic modeling, statistical
analysis, competitive analysis, SWOT, and an executive-summary curation
folder). Every category function is defensive: missing/empty input
DataFrames produce a logged warning and an empty list of created files,
never a crash, since not every run has every optional table (e.g. topic
modeling with too little data, or no Iranian airline configured).
"""

from __future__ import annotations

import re
import shutil
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import RATING_COLUMNS, setup_logging, get_settings

logger = setup_logging()

_DEFAULT_PALETTE = [
    "#2e6f95", "#e07b39", "#4a9e5c", "#c0392b", "#8e5ba6", "#d4ac0d",
    "#16a085", "#7f8c8d", "#e91e8c", "#2c3e50", "#f39c12", "#27ae60",
    "#9b59b6", "#a93226", "#1abc9c", "#34495e",
]

_airline_color_cache: dict[str, str] = {}


def slugify(name: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", str(name).strip().lower()).strip("_")
    return slug or "unknown"


def _viz_settings() -> dict:
    return get_settings().get("visualization", {})


def _figsize() -> tuple[float, float]:
    settings = _viz_settings()
    return (settings.get("figure_width", 12), settings.get("figure_height", 7))


def get_airline_color_map(airline_names: list[str]) -> dict[str, str]:
    """رنگ ثابتی به هر ایرلاین اختصاص می‌دهد که در تمام نمودارهای این اجرا حفظ می‌شود."""
    global _airline_color_cache
    new_names = sorted(set(airline_names) - set(_airline_color_cache))
    for name in new_names:
        _airline_color_cache[name] = _DEFAULT_PALETTE[len(_airline_color_cache) % len(_DEFAULT_PALETTE)]
    return {name: _airline_color_cache[name] for name in airline_names}


def _new_figure(width_scale: float = 1.0, height_scale: float = 1.0, polar: bool = False):
    settings = _viz_settings()
    width, height = _figsize()
    bg = settings.get("background_color", "white")
    fig = plt.figure(figsize=(width * width_scale, height * height_scale))
    fig.patch.set_facecolor(bg)
    ax = fig.add_subplot(111, polar=polar)
    ax.set_facecolor(bg)
    return fig, ax


def _style_axes(ax, title: str, xlabel: str = "", ylabel: str = "") -> None:
    settings = _viz_settings()
    ax.set_title(title, fontsize=settings.get("title_font_size", 15))
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=settings.get("label_font_size", 11))
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=settings.get("label_font_size", 11))
    ax.tick_params(labelsize=settings.get("font_size", 11))
    legend = ax.get_legend()
    if legend:
        legend.set_title(legend.get_title().get_text(), prop={"size": settings.get("legend_font_size", 10)})
        for text in legend.get_texts():
            text.set_fontsize(settings.get("legend_font_size", 10))


def save_figure(fig, output_path: str | Path) -> Path:
    """یک شکل matplotlib را طبق تنظیمات (DPI، فرمت‌های اضافه، بستن بعد از ذخیره) ذخیره می‌کند."""
    settings = _viz_settings()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    dpi = settings.get("dpi", 300)
    fig.tight_layout()
    fig.savefig(output_path, dpi=dpi, facecolor=fig.get_facecolor())

    if settings.get("save_svg", False):
        fig.savefig(output_path.with_suffix(".svg"), facecolor=fig.get_facecolor())
    if settings.get("save_pdf", False):
        fig.savefig(output_path.with_suffix(".pdf"), facecolor=fig.get_facecolor())

    if settings.get("close_figures_after_save", True):
        plt.close(fig)

    logger.info("نمودار ذخیره شد: %s", output_path)
    return output_path


def _low_sample_threshold() -> int:
    return _viz_settings().get("low_sample_threshold", 10)


def _horizontal_bar(labels: list[str], values: list[float], title: str, xlabel: str,
                     output_path: str | Path, colors=None, value_fmt: str = "{:.2f}",
                     extra_labels: list[str] | None = None, low_sample_mask: list[bool] | None = None) -> Path | None:
    """نمودار میله‌ای افقی با مقدار (و اختیاراً برچسب اضافه مثل تعداد نظرات) روی هر میله."""
    if not labels:
        return None
    fig, ax = _new_figure(height_scale=max(1.0, 0.4 * len(labels)))
    bar_colors = colors if colors is not None else "#2e6f95"
    bars = ax.barh(labels, values, color=bar_colors)
    ax.invert_yaxis()
    for i, bar in enumerate(bars):
        text = value_fmt.format(values[i]) if pd.notna(values[i]) else "n/a"
        if extra_labels is not None:
            text += f" ({extra_labels[i]})"
        ax.text(bar.get_width(), bar.get_y() + bar.get_height() / 2, f" {text}", va="center", fontsize=9)
        if low_sample_mask is not None and low_sample_mask[i]:
            bar.set_alpha(0.45)
    _style_axes(ax, title, xlabel=xlabel)
    return save_figure(fig, output_path)


def _heatmap(matrix: pd.DataFrame, title: str, output_path: str | Path, cmap: str = "RdYlGn",
             center_zero: bool = False, value_fmt: str = "{:.2f}") -> Path | None:
    """Heatmap ساده (بدون وابستگی به seaborn) با مقدار عددی نوشته‌شده در هر خانه."""
    if matrix.empty:
        return None
    fig, ax = _new_figure(width_scale=max(1.0, 0.5 * len(matrix.columns) / 6),
                           height_scale=max(1.0, 0.35 * len(matrix.index)))
    values = matrix.values.astype(float)
    if center_zero:
        vmax = np.nanmax(np.abs(values)) or 1.0
        im = ax.imshow(values, cmap=cmap, vmin=-vmax, vmax=vmax, aspect="auto")
    else:
        im = ax.imshow(values, cmap=cmap, aspect="auto")

    ax.set_xticks(range(len(matrix.columns)))
    ax.set_xticklabels(matrix.columns, rotation=45, ha="right")
    ax.set_yticks(range(len(matrix.index)))
    ax.set_yticklabels(matrix.index)

    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            if not np.isnan(values[i, j]):
                ax.text(j, i, value_fmt.format(values[i, j]), ha="center", va="center", fontsize=8)

    fig.colorbar(im, ax=ax, shrink=0.8)
    _style_axes(ax, title)
    return save_figure(fig, output_path)


def _radar_chart(categories: list[str], values: list[float], title: str, output_path: str | Path,
                  color: str = "#2e6f95", value_range: tuple[float, float] = (1, 5)) -> Path | None:
    if not categories:
        return None
    angles = np.linspace(0, 2 * np.pi, len(categories), endpoint=False).tolist()
    plot_values = list(values) + [values[0]]
    plot_angles = angles + angles[:1]

    fig, ax = _new_figure(polar=True)
    ax.plot(plot_angles, plot_values, color=color, linewidth=2)
    ax.fill(plot_angles, plot_values, color=color, alpha=0.25)
    ax.set_xticks(angles)
    ax.set_xticklabels(categories, fontsize=9)
    ax.set_ylim(value_range)
    ax.set_title(title, fontsize=_viz_settings().get("title_font_size", 15), pad=24)
    return save_figure(fig, output_path)


def _scatter_quadrant(df: pd.DataFrame, x_col: str, y_col: str, label_col: str, title: str,
                       xlabel: str, ylabel: str, output_path: str | Path,
                       size_col: str | None = None, color_col: str | None = None) -> Path | None:
    if df.empty:
        return None
    fig, ax = _new_figure()
    sizes = (df[size_col] / df[size_col].max() * 400 + 40) if size_col and size_col in df.columns else 120

    if color_col and color_col in df.columns:
        categories = sorted(df[color_col].dropna().unique())
        color_map = {cat: _DEFAULT_PALETTE[i % len(_DEFAULT_PALETTE)] for i, cat in enumerate(categories)}
        colors = df[color_col].map(color_map)
        for cat in categories:
            subset = df[df[color_col] == cat]
            subset_sizes = (subset[size_col] / df[size_col].max() * 400 + 40) if size_col and size_col in df.columns else 120
            ax.scatter(subset[x_col], subset[y_col], s=subset_sizes, color=color_map[cat], label=cat, alpha=0.8, edgecolors="white")
        ax.legend(title=color_col, fontsize=9)
    else:
        ax.scatter(df[x_col], df[y_col], s=sizes, color="#2e6f95", alpha=0.8, edgecolors="white")

    for _, row in df.iterrows():
        ax.annotate(str(row[label_col]), (row[x_col], row[y_col]), fontsize=8, xytext=(4, 4), textcoords="offset points")

    ax.axhline(df[y_col].median(), color="grey", linestyle="--", linewidth=1)
    ax.axvline(df[x_col].median(), color="grey", linestyle="--", linewidth=1)
    _style_axes(ax, title, xlabel=xlabel, ylabel=ylabel)
    return save_figure(fig, output_path)


# ---------------------------------------------------------------------------
# 1. Data quality charts
# ---------------------------------------------------------------------------

def export_data_quality_charts(df: pd.DataFrame, output_dir: Path) -> list[Path]:
    """نمودارهای کیفیت داده: تعداد نظرات، مقادیر گمشده، اعتبار نظرات/تاریخ/امتیاز، بازه‌ی زمانی."""
    out_dir = Path(output_dir) / "data_quality"
    created: list[Path] = []
    if df.empty or "airline_name" not in df.columns:
        logger.warning("داده‌ای برای نمودارهای کیفیت داده وجود ندارد.")
        return created

    airlines = sorted(df["airline_name"].dropna().unique())
    colors = [get_airline_color_map(airlines)[a] for a in airlines]

    counts = df["airline_name"].value_counts().reindex(airlines)
    created.append(_horizontal_bar(airlines, counts.tolist(), "Review Count by Airline", "Number of Reviews",
                                    out_dir / "review_count_by_airline.png", colors=colors, value_fmt="{:.0f}"))

    key_columns = [c for c in ("comment", "date_flown", "type_of_traveller", "seat_type", *RATING_COLUMNS) if c in df.columns]
    if key_columns:
        missing_pct = (df[key_columns].isna().mean() * 100).sort_values(ascending=False)
        created.append(_horizontal_bar(missing_pct.index.tolist(), missing_pct.tolist(), "Missing Values by Column",
                                        "Missing %", out_dir / "missing_values_by_column.png", value_fmt="{:.1f}%"))

        missing_by_airline = df.groupby("airline_name")[key_columns].apply(lambda g: g.isna().any(axis=1).mean() * 100).reindex(airlines)
        created.append(_horizontal_bar(airlines, missing_by_airline.tolist(), "Missing Values by Airline (any key field)",
                                        "% Rows with Missing Data", out_dir / "missing_values_by_airline.png",
                                        colors=colors, value_fmt="{:.1f}%"))

    if "is_valid_comment" in df.columns:
        valid_pct = (df.groupby("airline_name")["is_valid_comment"].mean() * 100).reindex(airlines)
        created.append(_horizontal_bar(airlines, valid_pct.tolist(), "Valid Comments by Airline", "% Valid Comments",
                                        out_dir / "valid_comments_by_airline.png", colors=colors, value_fmt="{:.1f}%"))

    if "is_near_duplicate" in df.columns:
        dup_counts = df.groupby("airline_name")["is_near_duplicate"].sum().reindex(airlines).fillna(0)
        created.append(_horizontal_bar(airlines, dup_counts.tolist(), "Near-Duplicate Reviews by Airline (flagged, not removed)",
                                        "Count", out_dir / "duplicate_reviews_by_airline.png", colors=colors, value_fmt="{:.0f}"))

    if "valid_rating_count" in df.columns:
        rating_coverage = (df.groupby("airline_name")["valid_rating_count"].apply(lambda s: (s > 0).mean() * 100)).reindex(airlines)
        created.append(_horizontal_bar(airlines, rating_coverage.tolist(), "Rating Coverage by Airline",
                                        "% Reviews with >=1 Valid Rating", out_dir / "rating_coverage_by_airline.png",
                                        colors=colors, value_fmt="{:.1f}%"))

    if "date_flown_parsed" in df.columns:
        date_ranges = df.dropna(subset=["date_flown_parsed"]).groupby("airline_name")["date_flown_parsed"].agg(["min", "max"]).reindex(airlines).dropna()
        if not date_ranges.empty:
            fig, ax = _new_figure(height_scale=max(1.0, 0.4 * len(date_ranges)))
            for i, (airline, row) in enumerate(date_ranges.iterrows()):
                ax.plot([row["min"], row["max"]], [i, i], color=get_airline_color_map([airline])[airline], linewidth=6, solid_capstyle="round")
            ax.set_yticks(range(len(date_ranges)))
            ax.set_yticklabels(date_ranges.index)
            ax.invert_yaxis()
            _style_axes(ax, "Date Coverage by Airline", xlabel="Date Flown")
            created.append(save_figure(fig, out_dir / "date_coverage_by_airline.png"))

    return [p for p in created if p is not None]


# ---------------------------------------------------------------------------
# 2. Descriptive / rating charts
# ---------------------------------------------------------------------------

def export_rating_charts(df: pd.DataFrame, descriptive_report: dict[str, pd.DataFrame], output_dir: Path) -> list[Path]:
    """نمودارهای توصیفی امتیازات: میانگین/فاصله‌اطمینان هر شاخص، توزیع، heatmap، radar، شکاف بازار."""
    out_dir = Path(output_dir) / "ratings"
    created: list[Path] = []
    if df.empty or "airline_name" not in df.columns:
        return created

    airlines = sorted(df["airline_name"].dropna().unique())
    color_map = get_airline_color_map(airlines)
    by_airline = descriptive_report.get("by_airline", pd.DataFrame())
    present_ratings = [c for c in RATING_COLUMNS if c in df.columns]

    if not by_airline.empty:
        for column in present_ratings:
            subset = by_airline[by_airline["rating_column"] == column].set_index("airline_name").reindex(airlines).dropna(subset=["mean"])
            if subset.empty:
                continue
            sorted_subset = subset.sort_values("mean", ascending=False)
            colors = [color_map[a] for a in sorted_subset.index]
            fig, ax = _new_figure(height_scale=max(1.0, 0.4 * len(sorted_subset)))
            errors = [(sorted_subset["mean"] - sorted_subset["ci_95_low"]).clip(lower=0), (sorted_subset["ci_95_high"] - sorted_subset["mean"]).clip(lower=0)]
            ax.barh(sorted_subset.index, sorted_subset["mean"], xerr=errors, color=colors, capsize=3)
            ax.invert_yaxis()
            _style_axes(ax, f"Mean {column.replace('_', ' ').title()} by Airline (95% CI)", xlabel="Mean Rating (1-5)")
            created.append(save_figure(fig, out_dir / f"mean_{column}_by_airline.png"))

        heatmap_matrix = by_airline.pivot(index="airline_name", columns="rating_column", values="mean").reindex(airlines)
        created.append(_heatmap(heatmap_matrix, "Rating Heatmap: Airlines x Metrics", out_dir / "rating_heatmap_airlines.png"))

    if "composite_score_weighted" in df.columns:
        for airline in airlines:
            values = df.loc[df["airline_name"] == airline, "composite_score_weighted"].dropna()
            if len(values) < 2:
                continue
            fig, ax = _new_figure()
            ax.hist(values, bins=np.arange(0.5, 5.6, 0.5), color=color_map[airline], edgecolor="white")
            _style_axes(ax, f"Rating Distribution - {airline} (n={len(values)})", xlabel="Composite Score", ylabel="Number of Reviews")
            created.append(save_figure(fig, out_dir / f"rating_distribution_{slugify(airline)}.png"))

        box_data = [df.loc[df["airline_name"] == a, "composite_score_weighted"].dropna() for a in airlines]
        non_empty = [(a, d) for a, d in zip(airlines, box_data) if len(d) >= 2]
        if non_empty:
            names, data = zip(*non_empty)
            fig, ax = _new_figure(height_scale=max(1.0, 0.4 * len(names)))
            ax.boxplot(data, vert=False, patch_artist=True, boxprops={"facecolor": "#cfe3ee"})
            ax.set_yticks(range(1, len(names) + 1))
            ax.set_yticklabels(names)
            _style_axes(ax, "Composite Score Boxplot by Airline", xlabel="Composite Score")
            created.append(save_figure(fig, out_dir / "rating_boxplot_by_airline.png"))

        violin_candidates = [(a, d) for a, d in zip(airlines, box_data) if len(d) >= _low_sample_threshold()]
        if len(violin_candidates) >= 2:
            names, data = zip(*violin_candidates)
            fig, ax = _new_figure(height_scale=max(1.0, 0.4 * len(names)))
            ax.violinplot(data, vert=False, showmeans=True)
            ax.set_yticks(range(1, len(names) + 1))
            ax.set_yticklabels(names)
            _style_axes(ax, "Composite Score Violin Plot by Airline", xlabel="Composite Score")
            created.append(save_figure(fig, out_dir / "rating_violin_by_airline.png"))

    if not by_airline.empty:
        market_means = by_airline.groupby("rating_column")["mean"].mean()
        for airline in airlines:
            airline_rows = by_airline[(by_airline["airline_name"] == airline)].set_index("rating_column")
            categories = [c for c in present_ratings if c in airline_rows.index]
            if len(categories) < 3:
                continue
            values = airline_rows.loc[categories, "mean"].tolist()
            created.append(_radar_chart([c.replace("_", " ").title() for c in categories], values,
                                         f"Airline Profile - {airline}", out_dir / f"airline_profile_{slugify(airline)}_radar.png",
                                         color=color_map[airline]))

            gaps = [airline_rows.loc[c, "mean"] - market_means.get(c, np.nan) for c in categories]
            created.append(_horizontal_bar([c.replace("_", " ").title() for c in categories], gaps,
                                            f"Market Gap - {airline}", "Gap vs Market Mean",
                                            out_dir / f"market_gap_{slugify(airline)}.png",
                                            colors=["#4a9e5c" if g >= 0 else "#c0392b" for g in gaps]))

    return [p for p in created if p is not None]


# ---------------------------------------------------------------------------
# 3. Ranking charts
# ---------------------------------------------------------------------------

def export_ranking_charts(ranking_df: pd.DataFrame, per_metric_df: pd.DataFrame, consistency_df: pd.DataFrame,
                           output_dir: Path) -> list[Path]:
    """رتبه‌بندی کلی (Bayesian)، رتبه‌بندی هر شاخص، و رتبه‌بندی ثبات خدمات."""
    out_dir = Path(output_dir) / "rankings"
    created: list[Path] = []

    if not ranking_df.empty:
        colors = [get_airline_color_map(ranking_df["airline_name"].tolist())[a] for a in ranking_df["airline_name"]]
        created.append(_horizontal_bar(
            ranking_df["airline_name"].tolist(), ranking_df["bayesian_score"].tolist(),
            "Overall Airline Ranking (Bayesian Weighted Score)", "Bayesian Score",
            out_dir / "airline_overall_ranking.png", colors=colors,
            extra_labels=[f"rank {r}, n={n}" for r, n in zip(ranking_df["rank"], ranking_df["n_reviews"])],
        ))

    if not per_metric_df.empty:
        for metric, group in per_metric_df.groupby("metric"):
            group = group.sort_values("bayesian_score", ascending=False)
            colors = [get_airline_color_map(group["airline_name"].tolist())[a] for a in group["airline_name"]]
            created.append(_horizontal_bar(
                group["airline_name"].tolist(), group["bayesian_score"].tolist(),
                f"Ranking by {metric.replace('_', ' ').title()}", "Bayesian Score",
                out_dir / f"ranking_by_{metric}.png", colors=colors,
                extra_labels=[f"n={n}" for n in group["n_reviews"]],
            ))

    if not consistency_df.empty and "airline_name" in consistency_df.columns:
        sorted_consistency = consistency_df.sort_values("service_consistency_score", ascending=False)
        colors = [get_airline_color_map(sorted_consistency["airline_name"].tolist())[a] for a in sorted_consistency["airline_name"]]
        created.append(_horizontal_bar(
            sorted_consistency["airline_name"].tolist(), sorted_consistency["service_consistency_score"].tolist(),
            "Service Consistency Ranking (0-100, higher = more consistent)", "Consistency Score",
            out_dir / "ranking_by_service_consistency.png", colors=colors, value_fmt="{:.0f}",
        ))

    return [p for p in created if p is not None]


# ---------------------------------------------------------------------------
# 4. Sentiment charts
# ---------------------------------------------------------------------------

def export_sentiment_charts(df: pd.DataFrame, output_dir: Path) -> list[Path]:
    """سهم احساسات هر ایرلاین، توزیع امتیاز احساس، همبستگی با امتیاز عددی، ناسازگاری متن-امتیاز."""
    out_dir = Path(output_dir) / "sentiment"
    created: list[Path] = []
    if df.empty or "sentiment_label" not in df.columns or "airline_name" not in df.columns:
        return created

    airlines = sorted(df["airline_name"].dropna().unique())
    color_map = get_airline_color_map(airlines)

    share = pd.crosstab(df["airline_name"], df["sentiment_label"], normalize="index").reindex(airlines) * 100
    label_colors = {"positive": "#4a9e5c", "negative": "#c0392b", "neutral": "#7f8c8d", "mixed": "#d4ac0d"}
    fig, ax = _new_figure(height_scale=max(1.0, 0.4 * len(airlines)))
    left = np.zeros(len(share))
    for label in [l for l in ("positive", "neutral", "mixed", "negative") if l in share.columns]:
        ax.barh(share.index, share[label], left=left, color=label_colors.get(label, "#2e6f95"), label=label.title())
        left += share[label].values
    ax.invert_yaxis()
    ax.legend(title="Sentiment", loc="lower right")
    _style_axes(ax, "Sentiment Share by Airline", xlabel="% of Reviews")
    created.append(save_figure(fig, out_dir / "sentiment_share_by_airline.png"))

    if "sentiment_score" in df.columns:
        fig, ax = _new_figure()
        ax.hist(df["sentiment_score"].dropna(), bins=30, color="#2e6f95", edgecolor="white")
        _style_axes(ax, "Sentiment Score Distribution (Market)", xlabel="Sentiment Score (-1 to 1)", ylabel="Number of Reviews")
        created.append(save_figure(fig, out_dir / "sentiment_score_distribution.png"))

        if "composite_score_weighted" in df.columns:
            paired = df[["sentiment_score", "composite_score_weighted"]].dropna()
            if len(paired) >= 5:
                fig, ax = _new_figure()
                ax.scatter(paired["composite_score_weighted"], paired["sentiment_score"], alpha=0.3, s=15, color="#2e6f95")
                _style_axes(ax, "Sentiment Score vs Numeric Rating", xlabel="Composite Score", ylabel="Sentiment Score")
                created.append(save_figure(fig, out_dir / "sentiment_rating_correlation.png"))

    if "expected_label_from_rating" in df.columns:
        cross = pd.crosstab(df["sentiment_label"], df["expected_label_from_rating"])
        created.append(_heatmap(cross, "Sentiment vs Rating-Expected Label (Consistency Matrix)",
                                 out_dir / "sentiment_rating_mismatch_matrix.png", cmap="Blues", value_fmt="{:.0f}"))

    for group_column, filename in (("type_of_traveller", "sentiment_by_traveller_type.png"), ("seat_type", "sentiment_by_seat_type.png")):
        if group_column in df.columns:
            group_share = pd.crosstab(df[group_column], df["sentiment_label"], normalize="index") * 100
            if not group_share.empty:
                created.append(_heatmap(group_share, f"Sentiment Share by {group_column.replace('_', ' ').title()}",
                                         out_dir / filename, cmap="RdYlGn", value_fmt="{:.0f}%"))

    return [p for p in created if p is not None]


# ---------------------------------------------------------------------------
# 5. Aspect charts
# ---------------------------------------------------------------------------

def export_aspect_charts(aspects_df: pd.DataFrame, aspect_summary_df: pd.DataFrame, output_dir: Path) -> list[Path]:
    """اشاره‌ها/سهم/احساس هر جنبه، heatmap جنبه×ایرلاین، پروفایل جنبه‌ای هر ایرلاین."""
    out_dir = Path(output_dir) / "aspects"
    created: list[Path] = []
    if aspect_summary_df.empty:
        return created

    airlines = sorted(aspect_summary_df["airline_name"].dropna().unique())
    color_map = get_airline_color_map(airlines)

    mentions_pivot = aspect_summary_df.pivot(index="airline_name", columns="aspect", values="mention_count").reindex(airlines)
    created.append(_heatmap(mentions_pivot, "Aspect Mentions by Airline", out_dir / "aspect_mentions_heatmap.png",
                            cmap="Blues", value_fmt="{:.0f}"))

    sentiment_pivot = aspect_summary_df.pivot(index="airline_name", columns="aspect", values="net_score").reindex(airlines)
    created.append(_heatmap(sentiment_pivot, "Aspect Sentiment Heatmap (Net Score)", out_dir / "aspect_sentiment_heatmap.png",
                             center_zero=True))

    market_gap = sentiment_pivot.sub(sentiment_pivot.mean(axis=0), axis=1)
    created.append(_heatmap(market_gap, "Aspect Market Gap Heatmap (vs Market Average)",
                             out_dir / "aspect_market_gap_heatmap.png", center_zero=True))

    positive_rank = aspect_summary_df.sort_values("net_score", ascending=False).groupby("airline_name").head(1)
    negative_rank = aspect_summary_df.sort_values("net_score", ascending=True).groupby("airline_name").head(1)
    if not positive_rank.empty:
        ordered = positive_rank.set_index("airline_name").reindex(airlines).dropna()
        colors = [color_map[a] for a in ordered.index]
        created.append(_horizontal_bar(ordered.index.tolist(), ordered["net_score"].tolist(),
                                        "Top Positive Aspect by Airline", "Net Sentiment Score",
                                        out_dir / "positive_aspects_by_airline.png", colors=colors,
                                        extra_labels=ordered["aspect"].tolist()))
    if not negative_rank.empty:
        ordered = negative_rank.set_index("airline_name").reindex(airlines).dropna()
        colors = [color_map[a] for a in ordered.index]
        created.append(_horizontal_bar(ordered.index.tolist(), ordered["net_score"].tolist(),
                                        "Top Negative Aspect by Airline", "Net Sentiment Score",
                                        out_dir / "negative_aspects_by_airline.png", colors=colors,
                                        extra_labels=ordered["aspect"].tolist()))

    if not aspects_df.empty and "related_numeric_rating" in aspects_df.columns:
        by_aspect = aspects_df.groupby("aspect").agg(
            avg_sentiment=("aspect_sentiment_score", "mean"),
            avg_rating=("related_numeric_rating", "mean"),
        ).dropna()
        if len(by_aspect) >= 3:
            fig, ax = _new_figure()
            ax.scatter(by_aspect["avg_rating"], by_aspect["avg_sentiment"], s=100, color="#2e6f95")
            for aspect, row in by_aspect.iterrows():
                ax.annotate(aspect, (row["avg_rating"], row["avg_sentiment"]), fontsize=8, xytext=(4, 4), textcoords="offset points")
            _style_axes(ax, "Aspect Sentiment vs Related Numeric Rating", xlabel="Average Related Rating (1-5)", ylabel="Average Aspect Sentiment Score")
            created.append(save_figure(fig, out_dir / "aspect_sentiment_vs_rating.png"))

    for airline in airlines:
        airline_scores = aspect_summary_df[aspect_summary_df["airline_name"] == airline].set_index("aspect")["net_score"]
        if len(airline_scores) < 3:
            continue
        ordered = airline_scores.sort_values()
        colors = ["#4a9e5c" if v >= 0 else "#c0392b" for v in ordered]
        created.append(_horizontal_bar(ordered.index.tolist(), ordered.tolist(), f"Aspect Profile - {airline}",
                                        "Net Sentiment Score", out_dir / f"{slugify(airline)}_aspect_profile.png", colors=colors))

    return [p for p in created if p is not None]


# ---------------------------------------------------------------------------
# 6. Strengths / weaknesses charts
# ---------------------------------------------------------------------------

def export_strengths_weaknesses_charts(aspect_summary_df: pd.DataFrame, output_dir: Path) -> list[Path]:
    """پنج نقطه قوت/ضعف اصلی هر ایرلاین، ماتریس فراوانی-شدت، و ضعف‌های مشترک بازار."""
    out_dir = Path(output_dir) / "strengths_weaknesses"
    created: list[Path] = []
    if aspect_summary_df.empty:
        return created

    airlines = sorted(aspect_summary_df["airline_name"].dropna().unique())

    for airline in airlines:
        airline_df = aspect_summary_df[aspect_summary_df["airline_name"] == airline]
        top_strengths = airline_df.sort_values("net_score", ascending=False).head(5)
        top_weaknesses = airline_df.sort_values("net_score", ascending=True).head(5)

        if not top_strengths.empty:
            created.append(_horizontal_bar(top_strengths["aspect"].tolist(), top_strengths["net_score"].tolist(),
                                            f"Top 5 Strengths - {airline}", "Net Sentiment Score",
                                            out_dir / f"{slugify(airline)}_top_strengths.png", colors="#4a9e5c"))
        if not top_weaknesses.empty:
            created.append(_horizontal_bar(top_weaknesses["aspect"].tolist(), top_weaknesses["net_score"].tolist(),
                                            f"Top 5 Weaknesses - {airline}", "Net Sentiment Score",
                                            out_dir / f"{slugify(airline)}_top_weaknesses.png", colors="#c0392b"))

        if len(airline_df) >= 3:
            created.append(_scatter_quadrant(
                airline_df, x_col="mention_count", y_col="net_score", label_col="aspect",
                title=f"Strength/Weakness Priority Matrix - {airline}",
                xlabel="Mention Count (Importance Proxy)", ylabel="Net Sentiment Score",
                output_path=out_dir / f"{slugify(airline)}_strength_weakness_matrix.png",
            ))

    market_weak = aspect_summary_df[aspect_summary_df["net_score"] <= -0.15].groupby("aspect")["airline_name"].nunique().sort_values(ascending=False)
    if not market_weak.empty:
        created.append(_horizontal_bar(market_weak.index.tolist(), market_weak.tolist(),
                                        "Most Common Market Weaknesses (Number of Airlines Weak in Each Aspect)",
                                        "Number of Airlines", out_dir / "market_common_weaknesses.png", colors="#c0392b", value_fmt="{:.0f}"))

    return [p for p in created if p is not None]


# ---------------------------------------------------------------------------
# 7 & 8. Traveller type / seat type charts
# ---------------------------------------------------------------------------

def _group_comparison_charts(df: pd.DataFrame, aspects_df: pd.DataFrame, group_column: str, out_dir: Path,
                              label: str) -> list[Path]:
    created: list[Path] = []
    if group_column not in df.columns:
        return created

    if "composite_score_weighted" in df.columns:
        group_means = df.groupby(group_column)["composite_score_weighted"].mean().sort_values(ascending=False)
        created.append(_horizontal_bar(group_means.index.tolist(), group_means.tolist(),
                                        f"Average Rating by {label}", "Composite Score",
                                        out_dir / f"ratings_by_{slugify(group_column)}.png"))

    if "sentiment_label" in df.columns:
        share = pd.crosstab(df[group_column], df["sentiment_label"], normalize="index") * 100
        if not share.empty:
            created.append(_heatmap(share, f"Sentiment Share by {label}", out_dir / f"sentiment_by_{slugify(group_column)}.png",
                                     cmap="RdYlGn", value_fmt="{:.0f}%"))

    if not aspects_df.empty and group_column in aspects_df.columns:
        pivot = aspects_df.groupby([group_column, "aspect"])["aspect_sentiment_score"].mean().unstack()
        if not pivot.empty:
            created.append(_heatmap(pivot, f"Aspect Sentiment by {label}", out_dir / f"{slugify(group_column)}_aspect_heatmap.png",
                                     center_zero=True))

    return [p for p in created if p is not None]


def export_traveller_type_charts(df: pd.DataFrame, aspects_df: pd.DataFrame, output_dir: Path) -> list[Path]:
    """نمودارهای مقایسه‌ای نوع مسافر (Solo/Business/Couple/Family Leisure)."""
    return _group_comparison_charts(df, aspects_df, "type_of_traveller", Path(output_dir) / "traveller_types", "Traveller Type")


def export_seat_type_charts(df: pd.DataFrame, aspects_df: pd.DataFrame, output_dir: Path) -> list[Path]:
    """نمودارهای مقایسه‌ای نوع صندلی/کلاس پروازی."""
    return _group_comparison_charts(df, aspects_df, "seat_type", Path(output_dir) / "seat_types", "Seat Type")


# ---------------------------------------------------------------------------
# 9. Time trend charts
# ---------------------------------------------------------------------------

def export_time_trend_charts(rating_trend_df: pd.DataFrame, sentiment_trend_df: pd.DataFrame,
                              aspect_trend_df: pd.DataFrame, output_dir: Path, top_n_aspects: int = 5) -> list[Path]:
    """روند ماهانه‌ی امتیاز و احساس هر ایرلاین (با میانگین متحرک)، و روند پرتکرارترین جنبه‌ها در کل بازار."""
    out_dir = Path(output_dir) / "time_trends"
    created: list[Path] = []

    if not rating_trend_df.empty and "airline_name" in rating_trend_df.columns:
        color_map = get_airline_color_map(rating_trend_df["airline_name"].unique().tolist())
        for airline, group in rating_trend_df.groupby("airline_name"):
            group = group.sort_values("period")
            fig, ax = _new_figure()
            low_sample = group["n_reviews"] < _low_sample_threshold()
            ax.plot(group["period"], group["avg_rating"], marker="o", color=color_map[airline], label="Monthly Average",
                    alpha=0.5)
            ax.plot(group["period"], group["rolling_avg_3"], color=color_map[airline], linewidth=2, label="3-Month Rolling Avg")
            if low_sample.any():
                ax.scatter(group.loc[low_sample, "period"], group.loc[low_sample, "avg_rating"], marker="x", color="grey",
                           label=f"n < {_low_sample_threshold()}", zorder=5)
            ax.set_xticks(range(0, len(group), max(1, len(group) // 8)))
            ax.set_xticklabels(group["period"].iloc[::max(1, len(group) // 8)], rotation=45, ha="right")
            ax.legend()
            _style_axes(ax, f"Composite Score Trend - {airline}", xlabel="Period", ylabel="Composite Score")
            created.append(save_figure(fig, out_dir / f"{slugify(airline)}_composite_score_monthly.png"))

    if not sentiment_trend_df.empty and "airline_name" in sentiment_trend_df.columns:
        color_map = get_airline_color_map(sentiment_trend_df["airline_name"].unique().tolist())
        for airline, group in sentiment_trend_df.groupby("airline_name"):
            group = group.sort_values("period")
            fig, ax = _new_figure()
            ax.plot(group["period"], group["pct_positive"], color="#4a9e5c", marker="o", label="% Positive")
            ax.plot(group["period"], group["pct_negative"], color="#c0392b", marker="o", label="% Negative")
            ax.set_xticks(range(0, len(group), max(1, len(group) // 8)))
            ax.set_xticklabels(group["period"].iloc[::max(1, len(group) // 8)], rotation=45, ha="right")
            ax.legend()
            _style_axes(ax, f"Sentiment Trend - {airline}", xlabel="Period", ylabel="% of Reviews")
            created.append(save_figure(fig, out_dir / f"{slugify(airline)}_sentiment_monthly.png"))
    if not aspect_trend_df.empty:
        top_aspects = aspect_trend_df.groupby("aspect")["mention_count"].sum().sort_values(ascending=False).head(top_n_aspects).index
        for aspect in top_aspects:
            group = aspect_trend_df[aspect_trend_df["aspect"] == aspect].sort_values("period")
            fig, ax = _new_figure()
            ax.plot(group["period"], group["mention_share"], color="#2e6f95", marker="o")
            ax.set_xticks(range(0, len(group), max(1, len(group) // 8)))
            ax.set_xticklabels(group["period"].iloc[::max(1, len(group) // 8)], rotation=45, ha="right")
            _style_axes(ax, f"Mention Share Trend - {aspect.replace('_', ' ').title()}", xlabel="Period", ylabel="Share of All Mentions")
            created.append(save_figure(fig, out_dir / f"{slugify(aspect)}_trend.png"))

    return [p for p in created if p is not None]


def export_market_sentiment_trend_chart(market_sentiment_trend_df: pd.DataFrame, output_dir: Path) -> list[Path]:
    """روند سهم نظرات منفی در کل بازار (بدون تفکیک ایرلاین) -- ورودی باید خروجی
    build_sentiment_trend_table بدون group_column باشد."""
    out_dir = Path(output_dir) / "time_trends"
    if market_sentiment_trend_df.empty:
        return []

    group = market_sentiment_trend_df.sort_values("period")
    fig, ax = _new_figure()
    ax.plot(group["period"], group["pct_negative"], color="#c0392b", marker="o")
    ax.set_xticks(range(0, len(group), max(1, len(group) // 8)))
    ax.set_xticklabels(group["period"].iloc[::max(1, len(group) // 8)], rotation=45, ha="right")
    _style_axes(ax, "Market Negative Sentiment Trend", xlabel="Period", ylabel="% Negative Reviews")
    path = save_figure(fig, out_dir / "market_negative_sentiment_trend.png")
    return [path] if path else []


# ---------------------------------------------------------------------------
# 10. Topic modeling charts
# ---------------------------------------------------------------------------

def export_topic_modeling_charts(topics_df: pd.DataFrame, assignments_df: pd.DataFrame,
                                  sentiment_labels: pd.Series | None, output_dir: Path) -> list[Path]:
    """فراوانی/سهم موضوعات و احساس غالب هر موضوع."""
    out_dir = Path(output_dir) / "topic_modeling"
    created: list[Path] = []
    if topics_df.empty:
        return created

    name_column = "topic_name" if "topic_name" in topics_df.columns else "topic_id"
    share_column = "topic_share" if "topic_share" in topics_df.columns else None
    if share_column:
        sorted_topics = topics_df.sort_values(share_column, ascending=False)
        created.append(_horizontal_bar(sorted_topics[name_column].astype(str).tolist(), sorted_topics[share_column].tolist(),
                                        "Topic Frequency (Share of Market)", "Topic Share",
                                        out_dir / "topic_frequency.png", value_fmt="{:.1%}"))

    if assignments_df is not None and not assignments_df.empty and sentiment_labels is not None:
        merged = assignments_df.join(sentiment_labels.rename("sentiment_label"), how="inner")
        if not merged.empty:
            share = pd.crosstab(merged["topic_id"], merged["sentiment_label"], normalize="index") * 100
            if not share.empty:
                created.append(_heatmap(share, "Sentiment Share by Topic", out_dir / "topic_sentiment.png",
                                         cmap="RdYlGn", value_fmt="{:.0f}%"))

    return [p for p in created if p is not None]


# ---------------------------------------------------------------------------
# 11. Statistical analysis charts
# ---------------------------------------------------------------------------

def export_statistical_charts(correlation_df: pd.DataFrame, driver_importance_df: pd.DataFrame,
                               driver_target: str, statistical_tests_df: pd.DataFrame, output_dir: Path) -> list[Path]:
    """ماتریس همبستگی، اهمیت ویژگی‌های محرک رضایت، اندازه اثر آزمون‌های گروهی."""
    out_dir = Path(output_dir) / "statistical_analysis"
    created: list[Path] = []

    if not correlation_df.empty:
        created.append(_heatmap(correlation_df, "Rating Correlation Matrix", out_dir / "rating_correlation_matrix.png",
                                 cmap="RdBu_r", center_zero=True))

    if not driver_importance_df.empty:
        sorted_importance = driver_importance_df.sort_values("permutation_importance", ascending=True)
        filename = f"{slugify(driver_target)}_feature_importance.png" if driver_target else "driver_feature_importance.png"
        created.append(_horizontal_bar(sorted_importance["feature"].tolist(), sorted_importance["permutation_importance"].tolist(),
                                        f"Satisfaction Driver Importance ({driver_target or 'target'})", "Permutation Importance",
                                        out_dir / filename, value_fmt="{:.3f}"))

    if not statistical_tests_df.empty and "eta_squared" in statistical_tests_df.columns:
        labels = statistical_tests_df.get("grouping", statistical_tests_df.index.astype(str))
        created.append(_horizontal_bar(labels.tolist(), statistical_tests_df["eta_squared"].tolist(),
                                        "Effect Size (Eta Squared) by Grouping Variable", "Eta Squared",
                                        out_dir / "effect_sizes_by_metric.png", value_fmt="{:.3f}"))

    return [p for p in created if p is not None]


# ---------------------------------------------------------------------------
# 12. Competitive analysis charts
# ---------------------------------------------------------------------------

def export_competitive_charts(gaps_df: pd.DataFrame, consistency_df: pd.DataFrame,
                               performance_trend_matrix_df: pd.DataFrame, importance_performance_df: pd.DataFrame,
                               per_metric_df: pd.DataFrame, opportunities_df: pd.DataFrame, output_dir: Path) -> list[Path]:
    """شکاف رقابتی، ماتریس ثبات-عملکرد، ماتریس عملکرد-روند، ماتریس اهمیت-عملکرد، و فرصت‌های ایرلاین ایرانی."""
    out_dir = Path(output_dir) / "competitor_analysis"
    created: list[Path] = []

    if not gaps_df.empty and "airline_name" in gaps_df.columns:
        colors = ["#4a9e5c" if g >= 0 else "#c0392b" for g in gaps_df["gap_from_market"]]
        created.append(_horizontal_bar(gaps_df["airline_name"].tolist(), gaps_df["gap_from_market"].tolist(),
                                        "Competitive Gap from Market Average", "Gap from Market Mean",
                                        out_dir / "competitive_gap_by_airline.png", colors=colors))

    if not per_metric_df.empty:
        pivot = per_metric_df.pivot_table(index="airline_name", columns="metric", values="bayesian_score")
        created.append(_heatmap(pivot, "Competitive Benchmark Heatmap (Bayesian Score by Metric)",
                                 out_dir / "competitive_benchmark_heatmap.png"))

    if not gaps_df.empty and not consistency_df.empty:
        merged = gaps_df.merge(consistency_df, on="airline_name", how="inner")
        if not merged.empty:
            created.append(_scatter_quadrant(merged, x_col="service_consistency_score", y_col="gap_from_market",
                                              label_col="airline_name", title="Performance vs Consistency Matrix",
                                              xlabel="Service Consistency Score (0-100)", ylabel="Gap from Market Mean",
                                              output_path=out_dir / "performance_consistency_matrix.png"))

    if not performance_trend_matrix_df.empty:
        value_columns = [c for c in performance_trend_matrix_df.columns if c not in ("airline_name", "quadrant")]
        perf_col = value_columns[0] if value_columns else None
        trend_col = value_columns[1] if len(value_columns) > 1 else None
        if perf_col and trend_col:
            created.append(_scatter_quadrant(performance_trend_matrix_df, x_col=trend_col, y_col=perf_col,
                                              label_col="airline_name", title="Performance-Trend Matrix",
                                              xlabel="Trend Slope", ylabel="Performance Score",
                                              output_path=out_dir / "performance_trend_matrix.png",
                                              color_col="quadrant"))

    if not importance_performance_df.empty and "aspect" in importance_performance_df.columns:
        created.append(_scatter_quadrant(importance_performance_df, x_col="mention_share", y_col="net_score",
                                          label_col="aspect", title="Importance-Performance Matrix (Market-Wide Aspects)",
                                          xlabel="Mention Share (Importance Proxy)", ylabel="Net Sentiment Score",
                                          output_path=out_dir / "importance_performance_matrix.png",
                                          size_col="mention_count", color_col="zone"))

    if not opportunities_df.empty and "aspect" in opportunities_df.columns:
        sorted_opps = opportunities_df.sort_values("competitor_avg_net_score")
        colors = ["#4a9e5c" if t.startswith("تمایز") else "#d4ac0d" for t in sorted_opps.get("opportunity_type", [""] * len(sorted_opps))]
        created.append(_horizontal_bar(sorted_opps["aspect"].tolist(), sorted_opps["competitor_avg_net_score"].tolist(),
                                        "Iranian Airline Opportunity Matrix (Weak Competitor Aspects)",
                                        "Average Competitor Net Sentiment Score",
                                        out_dir / "iranian_airline_opportunity_matrix.png", colors=colors,
                                        extra_labels=[f"{n} weak competitors" for n in sorted_opps["n_weak_competitors"]]))

    return [p for p in created if p is not None]


# ---------------------------------------------------------------------------
# 13. SWOT charts
# ---------------------------------------------------------------------------

def export_swot_charts(swot_by_airline: dict[str, dict], output_dir: Path) -> list[Path]:
    """برای هر ایرلاین، تعداد بندهای هر بخش SWOT را به‌صورت نمودار میله‌ای خلاصه می‌کند."""
    out_dir = Path(output_dir) / "swot"
    created: list[Path] = []

    for airline, swot in (swot_by_airline or {}).items():
        categories = ["strengths", "weaknesses", "opportunities", "threats"]
        counts = [len(swot.get(c, [])) for c in categories]
        if sum(counts) == 0:
            continue
        colors = ["#4a9e5c", "#c0392b", "#2e6f95", "#d4ac0d"]
        fig, ax = _new_figure()
        ax.bar([c.title() for c in categories], counts, color=colors)
        _style_axes(ax, f"SWOT Summary - {airline}", ylabel="Number of Statements")
        created.append(save_figure(fig, out_dir / f"{slugify(airline)}_swot_summary.png"))

    return [p for p in created if p is not None]


# ---------------------------------------------------------------------------
# Executive summary curation
# ---------------------------------------------------------------------------

_EXECUTIVE_SUMMARY_SOURCES = [
    ("rankings/airline_overall_ranking.png", "01_airline_overall_ranking.png"),
    ("ratings/rating_heatmap_airlines.png", "02_rating_benchmark_heatmap.png"),
    ("sentiment/sentiment_share_by_airline.png", "03_sentiment_comparison.png"),
    ("strengths_weaknesses/market_common_weaknesses.png", "04_major_weaknesses.png"),
    ("aspects/aspect_sentiment_heatmap.png", "05_aspect_sentiment_heatmap.png"),
    ("competitor_analysis/performance_trend_matrix.png", "06_performance_trend_matrix.png"),
    ("time_trends/market_negative_sentiment_trend.png", "07_emerging_issues.png"),
    ("strengths_weaknesses/market_common_weaknesses.png", "08_market_common_complaints.png"),
    ("competitor_analysis/iranian_airline_opportunity_matrix.png", "09_iranian_airline_opportunities.png"),
    ("statistical_analysis/effect_sizes_by_metric.png", "10_service_improvement_priorities.png"),
]


def build_executive_summary_folder(figures_dir: Path) -> list[Path]:
    """مهم‌ترین نمودارها را با پیشوند شماره‌دار در outputs/figures/executive_summary کپی می‌کند
    تا مستقیماً قابل استفاده در PowerPoint باشند."""
    figures_dir = Path(figures_dir)
    dest_dir = figures_dir / "executive_summary"
    dest_dir.mkdir(parents=True, exist_ok=True)

    copied: list[Path] = []
    for source_relative, dest_name in _EXECUTIVE_SUMMARY_SOURCES:
        source_path = figures_dir / source_relative
        if source_path.exists():
            dest_path = dest_dir / dest_name
            shutil.copyfile(source_path, dest_path)
            copied.append(dest_path)
        else:
            logger.warning("نمودار منبع برای خلاصه‌ی مدیریتی پیدا نشد: %s", source_path)

    logger.info("پوشه‌ی خلاصه‌ی مدیریتی با %d نمودار ساخته شد.", len(copied))
    return copied
