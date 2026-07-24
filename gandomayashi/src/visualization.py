"""All chart generation: 18 standard charts per airline plus market-wide
comparison charts. Matplotlib only (no interactive/dashboard output). Every
chart is saved at >=300 DPI on a white background with bbox_inches="tight"
and closed immediately after saving to free memory. Airlines keep the same
color across every chart via build_airline_color_map().
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.aspect_matcher import get_aspect_display_names
from src.config import RATING_COLUMNS, Settings
from src.utils import ensure_dir, get_logger, safe_call, safe_slug

MARKET_LABEL = "Market (All Airlines)"
SENTIMENT_COLORS = {"positive": "#2ca02c", "negative": "#d62728", "neutral": "#7f7f7f"}


@lru_cache(maxsize=1)
def _color_map_for(airline_names: tuple[str, ...]) -> dict[str, tuple]:
    cmap = plt.get_cmap("tab20")
    ordered = sorted(airline_names)
    return {name: cmap(i % 20) for i, name in enumerate(ordered)}


def build_airline_color_map(airline_names: list[str]) -> dict[str, tuple]:
    """Stable color per airline, reused across every chart in this module."""
    return _color_map_for(tuple(sorted(set(airline_names))))


def _save(fig, output_path: Path, settings: Settings) -> None:
    ensure_dir(output_path.parent)
    fig.savefig(output_path, dpi=settings.dpi, bbox_inches="tight", facecolor=settings.background_color)
    plt.close(fig)


def _new_fig(settings: Settings, figsize: tuple[float, float] | None = None):
    fig, ax = plt.subplots(figsize=figsize or settings.figure_size, facecolor=settings.background_color)
    ax.set_facecolor(settings.background_color)
    return fig, ax


def _sorted_periods(values: pd.Series) -> list:
    return sorted(v for v in values.dropna().unique())


# --------------------------------------------------------------------------
# Per-airline charts (outputs/figures/airlines/<airline>/01..18)
# --------------------------------------------------------------------------

def chart_review_count_over_time(monthly: pd.DataFrame, airline: str, out_dir: Path, settings: Settings) -> None:
    sub = monthly[monthly["airline_name"] == airline].sort_values("flight_year_month")
    if sub.empty:
        return
    fig, ax = _new_fig(settings)
    ax.plot(sub["flight_year_month"], sub["n_reviews"], marker="o", color="#1f77b4")
    ax.set_title(f"Review Count Over Time - {airline}")
    ax.set_xlabel("Month")
    ax.set_ylabel("Number of Reviews")
    ax.tick_params(axis="x", rotation=45)
    _save(fig, out_dir / "01_review_count_over_time.png", settings)


def chart_sentiment_distribution(df_airline: pd.DataFrame, airline: str, out_dir: Path, settings: Settings) -> None:
    if "sentiment_label" not in df_airline.columns or df_airline.empty:
        return
    counts = df_airline["sentiment_label"].value_counts().reindex(["positive", "neutral", "negative"]).fillna(0)
    fig, ax = _new_fig(settings)
    colors = [SENTIMENT_COLORS[l] for l in counts.index]
    ax.bar(counts.index, counts.values, color=colors)
    ax.set_title(f"Sentiment Distribution - {airline}")
    ax.set_ylabel("Number of Reviews")
    for i, v in enumerate(counts.values):
        ax.text(i, v, f"{int(v)}", ha="center", va="bottom")
    _save(fig, out_dir / "02_sentiment_distribution.png", settings)


def chart_sentiment_trend(monthly: pd.DataFrame, airline: str, out_dir: Path, settings: Settings) -> None:
    sub = monthly[monthly["airline_name"] == airline].sort_values("flight_year_month")
    if sub.empty:
        return
    fig, ax = _new_fig(settings)
    for label in ("pct_positive", "pct_negative", "pct_neutral"):
        if label in sub.columns:
            ax.plot(sub["flight_year_month"], sub[label], marker="o", label=label.replace("pct_", ""),
                     color=SENTIMENT_COLORS[label.replace("pct_", "")])
    ax.set_title(f"Sentiment Trend - {airline}")
    ax.set_xlabel("Month")
    ax.set_ylabel("Percent of Reviews")
    ax.legend()
    ax.tick_params(axis="x", rotation=45)
    _save(fig, out_dir / "03_sentiment_trend.png", settings)


def chart_rating_means(df_airline: pd.DataFrame, airline: str, out_dir: Path, settings: Settings) -> None:
    cols = [c for c in RATING_COLUMNS if c in df_airline.columns]
    if not cols:
        return
    means = [pd.to_numeric(df_airline[c], errors="coerce").mean() for c in cols]
    fig, ax = _new_fig(settings)
    ax.barh(cols, means, color="#1f77b4")
    ax.set_title(f"Average Ratings - {airline}")
    ax.set_xlabel("Mean Rating (1-5)")
    ax.set_xlim(0, 5)
    _save(fig, out_dir / "04_rating_means.png", settings)


def chart_rating_distribution(df_airline: pd.DataFrame, airline: str, out_dir: Path, settings: Settings) -> None:
    cols = [c for c in RATING_COLUMNS if c in df_airline.columns]
    if not cols:
        return
    fig, ax = _new_fig(settings)
    bottom = np.zeros(len(cols))
    values = list(range(int(settings.rating_valid_min), int(settings.rating_valid_max) + 1))
    cmap = plt.get_cmap("RdYlGn")
    for v in values:
        pct = []
        for c in cols:
            numeric = pd.to_numeric(df_airline[c], errors="coerce")
            n = numeric.notna().sum()
            pct.append(100 * (numeric == v).sum() / n if n else 0)
        ax.barh(cols, pct, left=bottom, color=cmap((v - 1) / 4), label=f"Rating {v}")
        bottom += np.array(pct)
    ax.set_title(f"Rating Distribution - {airline}")
    ax.set_xlabel("Percent of Reviews")
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left")
    _save(fig, out_dir / "05_rating_distribution.png", settings)


def chart_rating_heatmap(df_airline: pd.DataFrame, airline: str, out_dir: Path, settings: Settings) -> None:
    cols = [c for c in RATING_COLUMNS if c in df_airline.columns]
    if not cols:
        return
    values = list(range(int(settings.rating_valid_min), int(settings.rating_valid_max) + 1))
    matrix = []
    for c in cols:
        numeric = pd.to_numeric(df_airline[c], errors="coerce")
        n = numeric.notna().sum()
        matrix.append([100 * (numeric == v).sum() / n if n else 0 for v in values])
    fig, ax = _new_fig(settings)
    im = ax.imshow(matrix, cmap="YlOrRd", aspect="auto")
    ax.set_xticks(range(len(values)))
    ax.set_xticklabels(values)
    ax.set_yticks(range(len(cols)))
    ax.set_yticklabels(cols)
    ax.set_xlabel("Rating Value")
    ax.set_title(f"Rating Heatmap - {airline}")
    fig.colorbar(im, ax=ax, label="% of Reviews")
    _save(fig, out_dir / "06_rating_heatmap.png", settings)


def chart_service_radar(df_airline: pd.DataFrame, airline: str, out_dir: Path, settings: Settings) -> None:
    cols = [c for c in RATING_COLUMNS if c in df_airline.columns]
    if not cols:
        return
    means = [pd.to_numeric(df_airline[c], errors="coerce").mean() for c in cols]
    means = [0 if pd.isna(m) else m for m in means]
    angles = np.linspace(0, 2 * np.pi, len(cols), endpoint=False).tolist()
    values = means + means[:1]
    angles += angles[:1]
    fig, ax = plt.subplots(figsize=settings.figure_size, subplot_kw={"polar": True}, facecolor=settings.background_color)
    ax.plot(angles, values, marker="o", color="#1f77b4")
    ax.fill(angles, values, alpha=0.25, color="#1f77b4")
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(cols, fontsize=8)
    ax.set_ylim(0, 5)
    ax.set_title(f"Service Radar Chart - {airline}")
    _save(fig, out_dir / "07_service_radar_chart.png", settings)


def _aspect_summary_for(aspect_df_airline: pd.DataFrame) -> pd.DataFrame:
    if aspect_df_airline.empty:
        return pd.DataFrame()
    display_names = get_aspect_display_names()
    rows = []
    for aspect, group in aspect_df_airline.groupby("aspect"):
        n = len(group)
        rows.append(
            {
                "aspect": aspect,
                "display_name": display_names.get(aspect, aspect),
                "n_mentions": n,
                "pct_positive": 100 * (group["sentiment_label"] == "positive").sum() / n,
                "pct_negative": 100 * (group["sentiment_label"] == "negative").sum() / n,
                "pct_neutral": 100 * (group["sentiment_label"] == "neutral").sum() / n,
            }
        )
    return pd.DataFrame(rows).sort_values("n_mentions", ascending=False)


def chart_aspect_mentions(aspect_df_airline: pd.DataFrame, airline: str, out_dir: Path, settings: Settings) -> None:
    summary = _aspect_summary_for(aspect_df_airline)
    if summary.empty:
        return
    fig, ax = _new_fig(settings)
    ax.barh(summary["display_name"], summary["n_mentions"], color="#1f77b4")
    ax.invert_yaxis()
    ax.set_title(f"Aspect Mention Frequency - {airline}")
    ax.set_xlabel("Number of Mentions")
    _save(fig, out_dir / "08_aspect_mentions.png", settings)


def chart_aspect_sentiment(aspect_df_airline: pd.DataFrame, airline: str, out_dir: Path, settings: Settings) -> None:
    summary = _aspect_summary_for(aspect_df_airline)
    if summary.empty:
        return
    fig, ax = _new_fig(settings)
    ax.barh(summary["display_name"], summary["pct_positive"], color=SENTIMENT_COLORS["positive"], label="Positive")
    ax.barh(summary["display_name"], summary["pct_negative"], left=summary["pct_positive"],
            color=SENTIMENT_COLORS["negative"], label="Negative")
    ax.barh(summary["display_name"], summary["pct_neutral"],
            left=summary["pct_positive"] + summary["pct_negative"], color=SENTIMENT_COLORS["neutral"], label="Neutral")
    ax.invert_yaxis()
    ax.set_title(f"Aspect Sentiment Breakdown - {airline}")
    ax.set_xlabel("Percent of Mentions")
    ax.legend(loc="lower right")
    _save(fig, out_dir / "09_aspect_sentiment.png", settings)


def _top_aspects_chart(summary: pd.DataFrame, sort_col: str, color: str, title: str, out_path: Path, settings: Settings, min_mentions: int = 3) -> None:
    filtered = summary[summary["n_mentions"] >= min_mentions].sort_values(sort_col, ascending=False).head(10)
    if filtered.empty:
        return
    fig, ax = _new_fig(settings)
    ax.barh(filtered["display_name"], filtered[sort_col], color=color)
    ax.invert_yaxis()
    ax.set_title(title)
    ax.set_xlabel("Percent of Mentions")
    _save(fig, out_path, settings)


def chart_positive_aspects(aspect_df_airline: pd.DataFrame, airline: str, out_dir: Path, settings: Settings) -> None:
    summary = _aspect_summary_for(aspect_df_airline)
    _top_aspects_chart(summary, "pct_positive", SENTIMENT_COLORS["positive"], f"Most Positive Aspects - {airline}",
                        out_dir / "10_positive_aspects.png", settings)


def chart_negative_aspects(aspect_df_airline: pd.DataFrame, airline: str, out_dir: Path, settings: Settings) -> None:
    summary = _aspect_summary_for(aspect_df_airline)
    _top_aspects_chart(summary, "pct_negative", SENTIMENT_COLORS["negative"], f"Most Negative Aspects - {airline}",
                        out_dir / "11_negative_aspects.png", settings)


def chart_neutral_aspects(aspect_df_airline: pd.DataFrame, airline: str, out_dir: Path, settings: Settings) -> None:
    summary = _aspect_summary_for(aspect_df_airline)
    _top_aspects_chart(summary, "pct_neutral", SENTIMENT_COLORS["neutral"], f"Most Neutral Aspects - {airline}",
                        out_dir / "12_neutral_aspects.png", settings)


def chart_traveller_type_distribution(df_airline: pd.DataFrame, airline: str, out_dir: Path, settings: Settings) -> None:
    traveller_col = settings.traveller_column if settings.traveller_column in df_airline.columns else "type_of_traveller"
    counts = df_airline[traveller_col].value_counts()
    if counts.empty:
        return
    fig, ax = _new_fig(settings)
    ax.bar(counts.index, counts.values, color="#1f77b4")
    ax.set_title(f"Traveller Type Distribution - {airline}")
    ax.set_ylabel("Number of Reviews")
    ax.tick_params(axis="x", rotation=30)
    _save(fig, out_dir / "13_traveller_type_distribution.png", settings)


def chart_sentiment_by_traveller_type(df_airline: pd.DataFrame, airline: str, out_dir: Path, settings: Settings) -> None:
    traveller_col = settings.traveller_column if settings.traveller_column in df_airline.columns else "type_of_traveller"
    if "sentiment_label" not in df_airline.columns:
        return
    pivot = pd.crosstab(df_airline[traveller_col], df_airline["sentiment_label"], normalize="index") * 100
    pivot = pivot.reindex(columns=["positive", "neutral", "negative"], fill_value=0)
    if pivot.empty:
        return
    fig, ax = _new_fig(settings)
    pivot.plot(kind="bar", stacked=True, ax=ax, color=[SENTIMENT_COLORS[c] for c in pivot.columns])
    ax.set_title(f"Sentiment by Traveller Type - {airline}")
    ax.set_ylabel("Percent of Reviews")
    ax.tick_params(axis="x", rotation=30)
    _save(fig, out_dir / "14_sentiment_by_traveller_type.png", settings)


def chart_ratings_by_traveller_type(df_airline: pd.DataFrame, airline: str, out_dir: Path, settings: Settings) -> None:
    traveller_col = settings.traveller_column if settings.traveller_column in df_airline.columns else "type_of_traveller"
    if "service_average_score" not in df_airline.columns:
        return
    means = df_airline.groupby(traveller_col)["service_average_score"].mean().dropna()
    if means.empty:
        return
    fig, ax = _new_fig(settings)
    ax.bar(means.index, means.values, color="#1f77b4")
    ax.set_title(f"Average Service Score by Traveller Type - {airline}")
    ax.set_ylabel("Average Service Score (1-5)")
    ax.set_ylim(0, 5)
    ax.tick_params(axis="x", rotation=30)
    _save(fig, out_dir / "15_ratings_by_traveller_type.png", settings)


def _terms_chart(term_counts: list[tuple[str, int]], color: str, title: str, out_path: Path, settings: Settings) -> None:
    if not term_counts:
        return
    terms, counts = zip(*term_counts[:15])
    fig, ax = _new_fig(settings)
    ax.barh(terms, counts, color=color)
    ax.invert_yaxis()
    ax.set_title(title)
    ax.set_xlabel("Frequency")
    _save(fig, out_path, settings)


def chart_positive_terms(term_counts: list[tuple[str, int]], airline: str, out_dir: Path, settings: Settings) -> None:
    _terms_chart(term_counts, SENTIMENT_COLORS["positive"], f"Top Positive Terms - {airline}",
                 out_dir / "16_positive_terms.png", settings)


def chart_negative_terms(term_counts: list[tuple[str, int]], airline: str, out_dir: Path, settings: Settings) -> None:
    _terms_chart(term_counts, SENTIMENT_COLORS["negative"], f"Top Negative Terms - {airline}",
                 out_dir / "17_negative_terms.png", settings)


def chart_neutral_terms(term_counts: list[tuple[str, int]], airline: str, out_dir: Path, settings: Settings) -> None:
    _terms_chart(term_counts, SENTIMENT_COLORS["neutral"], f"Top Neutral Terms - {airline}",
                 out_dir / "18_neutral_terms.png", settings)


def generate_airline_charts(
    airline: str,
    df_airline: pd.DataFrame,
    aspect_df_airline: pd.DataFrame,
    monthly: pd.DataFrame,
    term_tables: dict[str, pd.DataFrame],
    settings: Settings,
    output_root: Path,
) -> None:
    """Generate all 18 standard charts for one airline."""
    logger = get_logger()
    out_dir = ensure_dir(output_root / safe_slug(airline))

    def terms_for(label: str) -> list[tuple[str, int]]:
        table = term_tables.get(label, pd.DataFrame())
        if table.empty:
            return []
        sub = table[(table["airline_name"] == airline) & (table.get("ngram_size", 1) == 1)]
        return list(zip(sub["term"], sub["count"]))

    calls = [
        (chart_review_count_over_time, (monthly, airline, out_dir, settings)),
        (chart_sentiment_distribution, (df_airline, airline, out_dir, settings)),
        (chart_sentiment_trend, (monthly, airline, out_dir, settings)),
        (chart_rating_means, (df_airline, airline, out_dir, settings)),
        (chart_rating_distribution, (df_airline, airline, out_dir, settings)),
        (chart_rating_heatmap, (df_airline, airline, out_dir, settings)),
        (chart_service_radar, (df_airline, airline, out_dir, settings)),
        (chart_aspect_mentions, (aspect_df_airline, airline, out_dir, settings)),
        (chart_aspect_sentiment, (aspect_df_airline, airline, out_dir, settings)),
        (chart_positive_aspects, (aspect_df_airline, airline, out_dir, settings)),
        (chart_negative_aspects, (aspect_df_airline, airline, out_dir, settings)),
        (chart_neutral_aspects, (aspect_df_airline, airline, out_dir, settings)),
        (chart_traveller_type_distribution, (df_airline, airline, out_dir, settings)),
        (chart_sentiment_by_traveller_type, (df_airline, airline, out_dir, settings)),
        (chart_ratings_by_traveller_type, (df_airline, airline, out_dir, settings)),
        (chart_positive_terms, (terms_for("positive"), airline, out_dir, settings)),
        (chart_negative_terms, (terms_for("negative"), airline, out_dir, settings)),
        (chart_neutral_terms, (terms_for("neutral"), airline, out_dir, settings)),
    ]
    for func, args in calls:
        safe_call(logger, f"{func.__name__} ({airline})", func, *args)


# --------------------------------------------------------------------------
# Market comparison charts (outputs/figures/comparisons/)
# --------------------------------------------------------------------------

def chart_review_counts_per_airline(df: pd.DataFrame, out_dir: Path, settings: Settings) -> None:
    counts = df["airline_name"].value_counts().sort_values(ascending=True)
    fig, ax = _new_fig(settings, (settings.figure_size[0], max(settings.figure_size[1], 0.4 * len(counts))))
    ax.barh(counts.index, counts.values, color="#1f77b4")
    ax.set_title("Review Count by Airline")
    ax.set_xlabel("Number of Reviews")
    _save(fig, out_dir / "review_counts_per_airline.png", settings)


def chart_review_share_per_airline(df: pd.DataFrame, out_dir: Path, settings: Settings) -> None:
    counts = df["airline_name"].value_counts()
    fig, ax = _new_fig(settings)
    ax.pie(counts.values, labels=counts.index, autopct="%1.1f%%", textprops={"fontsize": 7})
    ax.set_title("Share of Total Reviews by Airline")
    _save(fig, out_dir / "review_share_per_airline.png", settings)


def chart_missing_data_percent(df: pd.DataFrame, out_dir: Path, settings: Settings) -> None:
    pct_missing = (df.isna().sum() / len(df) * 100).sort_values(ascending=False).head(20)
    fig, ax = _new_fig(settings)
    ax.barh(pct_missing.index, pct_missing.values, color="#d62728")
    ax.invert_yaxis()
    ax.set_title("Percent Missing Values by Column (Top 20)")
    ax.set_xlabel("Percent Missing")
    _save(fig, out_dir / "missing_data_percent.png", settings)


def chart_rating_coverage_heatmap(df: pd.DataFrame, out_dir: Path, settings: Settings) -> None:
    cols = [c for c in RATING_COLUMNS if c in df.columns]
    if not cols:
        return
    coverage = df.groupby("airline_name")[cols].apply(lambda g: g.notna().mean() * 100)
    fig, ax = _new_fig(settings, (settings.figure_size[0], max(settings.figure_size[1], 0.35 * len(coverage))))
    im = ax.imshow(coverage.values, cmap="YlGnBu", aspect="auto")
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels(cols, rotation=45, ha="right")
    ax.set_yticks(range(len(coverage.index)))
    ax.set_yticklabels(coverage.index)
    ax.set_title("Rating Column Coverage (%) by Airline")
    fig.colorbar(im, ax=ax, label="% Coverage")
    _save(fig, out_dir / "rating_coverage_heatmap.png", settings)


def chart_sentiment_percent_comparison(df: pd.DataFrame, out_dir: Path, settings: Settings) -> None:
    if "sentiment_label" not in df.columns:
        return
    pivot = pd.crosstab(df["airline_name"], df["sentiment_label"], normalize="index") * 100
    pivot = pivot.reindex(columns=["positive", "neutral", "negative"], fill_value=0).sort_values("positive")
    fig, ax = _new_fig(settings, (settings.figure_size[0], max(settings.figure_size[1], 0.35 * len(pivot))))
    pivot.plot(kind="barh", stacked=True, ax=ax, color=[SENTIMENT_COLORS[c] for c in pivot.columns])
    ax.set_title("Sentiment Mix by Airline")
    ax.set_xlabel("Percent of Reviews")
    _save(fig, out_dir / "sentiment_stacked_by_airline.png", settings)


def chart_avg_sentiment_score_by_airline(df: pd.DataFrame, out_dir: Path, settings: Settings) -> None:
    if "sentiment_score" not in df.columns:
        return
    means = df.groupby("airline_name")["sentiment_score"].mean().sort_values()
    fig, ax = _new_fig(settings, (settings.figure_size[0], max(settings.figure_size[1], 0.35 * len(means))))
    ax.barh(means.index, means.values, color="#1f77b4")
    ax.set_title("Average Sentiment Score by Airline")
    ax.set_xlabel("Average Sentiment Score (-1 to 1)")
    _save(fig, out_dir / "avg_sentiment_score_by_airline.png", settings)


def chart_sentiment_heatmap(df: pd.DataFrame, out_dir: Path, settings: Settings) -> None:
    if "sentiment_label" not in df.columns:
        return
    pivot = pd.crosstab(df["airline_name"], df["sentiment_label"], normalize="index") * 100
    pivot = pivot.reindex(columns=["positive", "neutral", "negative"], fill_value=0)
    fig, ax = _new_fig(settings, (settings.figure_size[0], max(settings.figure_size[1], 0.35 * len(pivot))))
    im = ax.imshow(pivot.values, cmap="RdYlGn", aspect="auto")
    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels(pivot.columns)
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels(pivot.index)
    ax.set_title("Sentiment Heatmap by Airline")
    fig.colorbar(im, ax=ax, label="% of Reviews")
    _save(fig, out_dir / "sentiment_heatmap_by_airline.png", settings)


def chart_rating_means_heatmap(df: pd.DataFrame, out_dir: Path, settings: Settings) -> None:
    cols = [c for c in RATING_COLUMNS if c in df.columns]
    if not cols:
        return
    means = df.groupby("airline_name")[cols].mean()
    fig, ax = _new_fig(settings, (settings.figure_size[0], max(settings.figure_size[1], 0.35 * len(means))))
    im = ax.imshow(means.values, cmap="RdYlGn", aspect="auto", vmin=1, vmax=5)
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels(cols, rotation=45, ha="right")
    ax.set_yticks(range(len(means.index)))
    ax.set_yticklabels(means.index)
    ax.set_title("Average Rating by Airline and Metric")
    fig.colorbar(im, ax=ax, label="Mean Rating (1-5)")
    _save(fig, out_dir / "rating_means_heatmap.png", settings)


def chart_rating_ranking_per_metric(df: pd.DataFrame, out_dir: Path, settings: Settings) -> None:
    cols = [c for c in RATING_COLUMNS if c in df.columns]
    for col in cols:
        means = df.groupby("airline_name")[col].mean().dropna().sort_values()
        if means.empty:
            continue
        fig, ax = _new_fig(settings, (settings.figure_size[0], max(settings.figure_size[1], 0.35 * len(means))))
        ax.barh(means.index, means.values, color="#1f77b4")
        ax.set_title(f"Airline Ranking - {col}")
        ax.set_xlabel("Mean Rating (1-5)")
        ax.set_xlim(0, 5)
        _save(fig, out_dir / f"ranking_{col}.png", settings)


def chart_service_average_ranking(ranking_df: pd.DataFrame, out_dir: Path, settings: Settings) -> None:
    if ranking_df.empty:
        return
    ranked = ranking_df.dropna(subset=["mean_service_average"]).sort_values("mean_service_average")
    if ranked.empty:
        return
    fig, ax = _new_fig(settings, (settings.figure_size[0], max(settings.figure_size[1], 0.35 * len(ranked))))
    ax.barh(ranked["airline_name"], ranked["mean_service_average"], color="#1f77b4")
    ax.set_title("Overall Service Average Ranking")
    ax.set_xlabel("Mean Service Average Score (1-5)")
    ax.set_xlim(0, 5)
    _save(fig, out_dir / "service_average_ranking.png", settings)


def chart_low_high_rating_percent(df: pd.DataFrame, out_dir: Path, settings: Settings) -> None:
    cols = [c for c in RATING_COLUMNS if c in df.columns]
    if not cols:
        return
    numeric = df[cols].apply(pd.to_numeric, errors="coerce")
    combined = numeric.stack()
    by_airline = df["airline_name"].reindex(numeric.stack().index.get_level_values(0)).values
    frame = pd.DataFrame({"airline_name": by_airline, "rating": combined.values})
    low_pct = frame.groupby("airline_name")["rating"].apply(lambda s: 100 * s.isin([1, 2]).sum() / s.notna().sum() if s.notna().sum() else 0)
    high_pct = frame.groupby("airline_name")["rating"].apply(lambda s: 100 * s.isin([4, 5]).sum() / s.notna().sum() if s.notna().sum() else 0)
    order = low_pct.sort_values().index
    fig, ax = _new_fig(settings, (settings.figure_size[0], max(settings.figure_size[1], 0.35 * len(order))))
    ax.barh(order, low_pct.reindex(order), color=SENTIMENT_COLORS["negative"], label="Low (1-2)")
    ax.barh(order, high_pct.reindex(order), left=low_pct.reindex(order), color=SENTIMENT_COLORS["positive"], label="High (4-5)")
    ax.set_title("Low vs High Rating Share by Airline")
    ax.set_xlabel("Percent of All Ratings")
    ax.legend()
    _save(fig, out_dir / "low_high_rating_share.png", settings)


def chart_radar_comparative(df: pd.DataFrame, out_dir: Path, settings: Settings, max_airlines: int = 14) -> None:
    cols = [c for c in RATING_COLUMNS if c in df.columns]
    if not cols:
        return
    means = df.groupby("airline_name")[cols].mean().dropna(how="all").head(max_airlines)
    if means.empty:
        return
    color_map = build_airline_color_map(means.index.tolist())
    angles = np.linspace(0, 2 * np.pi, len(cols), endpoint=False).tolist()
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(10, 10), subplot_kw={"polar": True}, facecolor=settings.background_color)
    for airline, row in means.iterrows():
        values = row.fillna(0).tolist()
        values += values[:1]
        ax.plot(angles, values, label=airline, color=color_map[airline], linewidth=1.3)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(cols, fontsize=8)
    ax.set_ylim(0, 5)
    ax.set_title("Comparative Service Radar - All Airlines")
    ax.legend(bbox_to_anchor=(1.3, 1.05), fontsize=7)
    _save(fig, out_dir / "radar_comparative_all_airlines.png", settings)


def chart_traveller_counts_by_airline(pivot: pd.DataFrame, out_dir: Path, settings: Settings) -> None:
    if pivot.empty:
        return
    fig, ax = _new_fig(settings, (settings.figure_size[0], max(settings.figure_size[1], 0.35 * len(pivot))))
    pivot.plot(kind="barh", stacked=True, ax=ax)
    ax.set_title("Traveller Type Counts by Airline")
    ax.set_xlabel("Number of Reviews")
    _save(fig, out_dir / "traveller_counts_by_airline.png", settings)


def chart_traveller_percent_by_airline(pivot: pd.DataFrame, out_dir: Path, settings: Settings) -> None:
    if pivot.empty:
        return
    pct = pivot.div(pivot.sum(axis=1), axis=0) * 100
    fig, ax = _new_fig(settings, (settings.figure_size[0], max(settings.figure_size[1], 0.35 * len(pct))))
    pct.plot(kind="barh", stacked=True, ax=ax)
    ax.set_title("Traveller Type Share by Airline (%)")
    ax.set_xlabel("Percent of Reviews")
    _save(fig, out_dir / "traveller_percent_by_airline.png", settings)


def chart_traveller_airline_heatmap(pivot: pd.DataFrame, out_dir: Path, settings: Settings) -> None:
    if pivot.empty:
        return
    fig, ax = _new_fig(settings, (settings.figure_size[0], max(settings.figure_size[1], 0.35 * len(pivot))))
    im = ax.imshow(pivot.values, cmap="YlGnBu", aspect="auto")
    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels(pivot.columns, rotation=30, ha="right")
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels(pivot.index)
    ax.set_title("Traveller Type vs Airline (Review Count)")
    fig.colorbar(im, ax=ax, label="Number of Reviews")
    _save(fig, out_dir / "traveller_airline_heatmap.png", settings)


def chart_aspect_frequency_market(aspect_df: pd.DataFrame, out_dir: Path, settings: Settings) -> None:
    if aspect_df.empty:
        return
    display_names = get_aspect_display_names()
    counts = aspect_df["aspect"].value_counts()
    labels = [display_names.get(a, a) for a in counts.index]
    fig, ax = _new_fig(settings)
    ax.barh(labels, counts.values, color="#1f77b4")
    ax.invert_yaxis()
    ax.set_title("Aspect Mention Frequency - Market")
    ax.set_xlabel("Number of Mentions")
    _save(fig, out_dir / "aspect_frequency_market.png", settings)


def chart_aspect_sentiment_heatmap(aspect_df: pd.DataFrame, out_dir: Path, settings: Settings) -> None:
    if aspect_df.empty:
        return
    display_names = get_aspect_display_names()
    pivot = aspect_df.pivot_table(index="airline_name", columns="aspect", values="sentiment_score", aggfunc="mean")
    pivot = pivot.rename(columns=display_names)
    if pivot.empty:
        return
    fig, ax = _new_fig(settings, (max(settings.figure_size[0], 0.6 * len(pivot.columns)), max(settings.figure_size[1], 0.35 * len(pivot))))
    im = ax.imshow(pivot.values, cmap="RdYlGn", aspect="auto", vmin=-1, vmax=1)
    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels(pivot.columns, rotation=45, ha="right")
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels(pivot.index)
    ax.set_title("Aspect Sentiment Heatmap by Airline")
    fig.colorbar(im, ax=ax, label="Average Sentiment Score")
    _save(fig, out_dir / "aspect_sentiment_heatmap.png", settings)


def generate_market_comparison_charts(
    df: pd.DataFrame,
    aspect_df: pd.DataFrame,
    ranking_df: pd.DataFrame,
    traveller_pivot: pd.DataFrame,
    settings: Settings,
    output_root: Path,
) -> None:
    """Generate every 14-airline comparison chart under
    outputs/figures/comparisons/."""
    logger = get_logger()
    out_dir = ensure_dir(output_root)
    calls = [
        (chart_review_counts_per_airline, (df, out_dir, settings)),
        (chart_review_share_per_airline, (df, out_dir, settings)),
        (chart_missing_data_percent, (df, out_dir, settings)),
        (chart_rating_coverage_heatmap, (df, out_dir, settings)),
        (chart_sentiment_percent_comparison, (df, out_dir, settings)),
        (chart_avg_sentiment_score_by_airline, (df, out_dir, settings)),
        (chart_sentiment_heatmap, (df, out_dir, settings)),
        (chart_rating_means_heatmap, (df, out_dir, settings)),
        (chart_rating_ranking_per_metric, (df, out_dir, settings)),
        (chart_service_average_ranking, (ranking_df, out_dir, settings)),
        (chart_low_high_rating_percent, (df, out_dir, settings)),
        (chart_radar_comparative, (df, out_dir, settings)),
        (chart_traveller_counts_by_airline, (traveller_pivot, out_dir, settings)),
        (chart_traveller_percent_by_airline, (traveller_pivot, out_dir, settings)),
        (chart_traveller_airline_heatmap, (traveller_pivot, out_dir, settings)),
        (chart_aspect_frequency_market, (aspect_df, out_dir, settings)),
        (chart_aspect_sentiment_heatmap, (aspect_df, out_dir, settings)),
    ]
    for func, args in calls:
        safe_call(logger, func.__name__, func, *args)
    logger.info("Market comparison charts written to %s", out_dir)
