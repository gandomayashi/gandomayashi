"""Traveller-type analysis: per (airline, type_of_traveller) statistics and
cross-cutting comparisons (business vs leisure, solo vs family, etc.).

Standardization of type_of_traveller values into the canonical
Solo/Couple/Family Leisure/Business/Other-Unknown categories happens in
src.data_cleaner.standardize_traveller_type; this module only analyzes the
already-standardized column.
"""

from __future__ import annotations

from collections import Counter

import numpy as np
import pandas as pd

from src.aspect_sentiment import aspect_summary_by_group
from src.config import RATING_COLUMNS, Settings
from src.utils import as_token_list, get_logger

BUSINESS_LEISURE_GROUPS = {
    "business": ["Business"],
    "leisure": ["Solo Leisure", "Couple Leisure", "Family Leisure"],
}
SOLO_FAMILY_GROUPS = {
    "solo": ["Solo Leisure"],
    "family": ["Family Leisure"],
}


def _top_terms(term_lists: pd.Series, top_n: int = 15) -> list[tuple[str, int]]:
    counter: Counter[str] = Counter()
    for terms in term_lists:
        counter.update(as_token_list(terms))
    return counter.most_common(top_n)


def traveller_type_summary(
    df: pd.DataFrame, settings: Settings, group_column: str = "airline_name"
) -> pd.DataFrame:
    """One row per (group, type_of_traveller): counts, share, text length,
    sentiment mix, average ratings/service score, and top words."""
    traveller_col = settings.traveller_column if settings.traveller_column in df.columns else "type_of_traveller"
    rating_cols = [c for c in settings.rating_columns if c in df.columns]

    df = df.copy()
    df["_word_count"] = df["comment_clean"].fillna("").str.split().apply(len)
    group_totals = df.groupby(group_column)["review_id"].count()

    rows = []
    for (group_val, traveller_type), sub in df.groupby([group_column, traveller_col], dropna=False):
        n = len(sub)
        total_for_group = group_totals.get(group_val, n)
        row = {
            group_column: group_val,
            "type_of_traveller": traveller_type,
            "n_reviews": n,
            "pct_of_group_reviews": round(100 * n / total_for_group, 2) if total_for_group else 0.0,
            "avg_comment_length_words": round(sub["_word_count"].mean(), 2),
        }
        if "sentiment_label" in sub.columns:
            for label in ("positive", "negative", "neutral"):
                row[f"pct_{label}"] = round(100 * (sub["sentiment_label"] == label).sum() / n, 2) if n else 0.0
            row["avg_sentiment_score"] = round(sub["sentiment_score"].mean(), 4) if "sentiment_score" in sub else np.nan
        for col in rating_cols:
            row[f"avg_{col}"] = round(pd.to_numeric(sub[col], errors="coerce").mean(), 3)
        if "service_average_score" in sub.columns:
            row["avg_service_average_score"] = round(sub["service_average_score"].mean(), 3)
        if "comment_filtered_lemmas" in sub.columns:
            row["top_words"] = _top_terms(sub["comment_filtered_lemmas"], top_n=15)
        rows.append(row)

    return pd.DataFrame(rows).sort_values([group_column, "n_reviews"], ascending=[True, False]).reset_index(drop=True)


def traveller_aspect_summary(
    aspect_df: pd.DataFrame, group_column: str = "airline_name"
) -> pd.DataFrame:
    """Per (group, traveller_type, aspect): mention counts and sentiment mix,
    reusing the generic aggregator from aspect_sentiment.py."""
    if aspect_df.empty:
        return pd.DataFrame()
    return aspect_summary_by_group(aspect_df, [group_column, "type_of_traveller"])


def _bucketed_comparison(df: pd.DataFrame, traveller_col: str, groups: dict[str, list[str]], settings: Settings) -> pd.DataFrame:
    rating_cols = [c for c in settings.rating_columns if c in df.columns]
    rows = []
    for label, values in groups.items():
        sub = df[df[traveller_col].isin(values)]
        n = len(sub)
        row = {"segment": label, "n_reviews": n}
        if "sentiment_score" in sub.columns:
            row["avg_sentiment_score"] = round(sub["sentiment_score"].mean(), 4) if n else np.nan
            for lbl in ("positive", "negative", "neutral"):
                row[f"pct_{lbl}"] = round(100 * (sub["sentiment_label"] == lbl).sum() / n, 2) if n else 0.0
        for col in rating_cols:
            row[f"avg_{col}"] = round(pd.to_numeric(sub[col], errors="coerce").mean(), 3) if n else np.nan
        if "service_average_score" in sub.columns:
            row["avg_service_average_score"] = round(sub["service_average_score"].mean(), 3) if n else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def business_vs_leisure(df: pd.DataFrame, settings: Settings) -> pd.DataFrame:
    traveller_col = settings.traveller_column if settings.traveller_column in df.columns else "type_of_traveller"
    return _bucketed_comparison(df, traveller_col, BUSINESS_LEISURE_GROUPS, settings)


def solo_vs_family(df: pd.DataFrame, settings: Settings) -> pd.DataFrame:
    traveller_col = settings.traveller_column if settings.traveller_column in df.columns else "type_of_traveller"
    return _bucketed_comparison(df, traveller_col, SOLO_FAMILY_GROUPS, settings)


def traveller_type_by_airline_heatmap_data(df: pd.DataFrame, settings: Settings) -> pd.DataFrame:
    """Pivot table: rows=airline, columns=traveller type, values=review count.
    Used directly by visualization.py for the traveller-type heatmap."""
    traveller_col = settings.traveller_column if settings.traveller_column in df.columns else "type_of_traveller"
    pivot = pd.pivot_table(
        df, index="airline_name", columns=traveller_col, values="review_id", aggfunc="count", fill_value=0
    )
    return pivot


def run_traveller_analysis(df: pd.DataFrame, aspect_df: pd.DataFrame, settings: Settings) -> dict[str, pd.DataFrame]:
    """Convenience entry point returning every traveller-type table used by
    the Excel export and visualizations."""
    logger = get_logger()
    result = {
        "traveller_summary_by_airline": traveller_type_summary(df, settings, "airline_name"),
        "traveller_aspect_summary": traveller_aspect_summary(aspect_df, "airline_name"),
        "business_vs_leisure": business_vs_leisure(df, settings),
        "solo_vs_family": solo_vs_family(df, settings),
        "traveller_airline_heatmap": traveller_type_by_airline_heatmap_data(df, settings),
    }
    logger.info("Traveller-type analysis complete")
    return result
