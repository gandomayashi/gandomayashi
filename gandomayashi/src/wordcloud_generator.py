"""Word cloud generation: overall/positive/negative/neutral clouds per
airline and for the whole market, plus positive/negative clouds for each of
the seven rated aspects. All images: white background, 300 DPI, stopwords
and airline names excluded, saved independently under outputs/wordclouds/.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from wordcloud import STOPWORDS as WC_DEFAULT_STOPWORDS
from wordcloud import WordCloud

from src.aspect_matcher import get_aspect_rating_columns
from src.config import CONTRAST_WORDS, INTENSIFIER_WORDS, NEGATION_WORDS, Settings
from src.text_preprocessor import build_stopword_set
from src.utils import ensure_dir, get_logger, safe_call, safe_slug

_MIN_WORDS_FOR_CLOUD = 5


def build_wordcloud_stopwords(airline_names: list[str]) -> set[str]:
    """Word clouds are purely visual, so negation/intensifier/contrast words
    (kept for sentiment scoring elsewhere) are excluded here too -- a cloud
    full of "not/very/but" is not informative."""
    return (
        build_stopword_set(airline_names)
        | set(WC_DEFAULT_STOPWORDS)
        | NEGATION_WORDS
        | INTENSIFIER_WORDS
        | CONTRAST_WORDS
    )


def save_wordcloud_image(text: str, output_path: Path, stopwords: set[str], settings: Settings) -> bool:
    """Render one word cloud PNG. Returns False (no file written) if there
    is not enough text to produce a meaningful image."""
    if not isinstance(text, str) or len(text.split()) < _MIN_WORDS_FOR_CLOUD:
        return False

    wc = WordCloud(
        width=1600,
        height=900,
        background_color=settings.background_color,
        stopwords=stopwords,
        collocations=True,
        max_words=150,
        prefer_horizontal=0.92,
        colormap="viridis",
        random_state=settings.random_seed,
    ).generate(text)

    ensure_dir(output_path.parent)
    fig = plt.figure(figsize=settings.figure_size)
    plt.imshow(wc, interpolation="bilinear")
    plt.axis("off")
    plt.tight_layout(pad=0)
    fig.savefig(output_path, dpi=settings.dpi, bbox_inches="tight", facecolor=settings.background_color)
    plt.close(fig)
    return True


def _generate_sentiment_clouds(
    df: pd.DataFrame, text_column: str, out_dir: Path, stopwords: set[str], settings: Settings
) -> None:
    logger = get_logger()
    overall_text = " ".join(df[text_column].dropna().astype(str))
    if safe_call(logger, "overall wordcloud", save_wordcloud_image, overall_text, out_dir / "overall_wordcloud.png", stopwords, settings):
        logger.info("Wrote overall_wordcloud.png -> %s", out_dir)

    if "sentiment_label" not in df.columns:
        return
    for label in ("positive", "negative", "neutral"):
        subset_text = " ".join(df.loc[df["sentiment_label"] == label, text_column].dropna().astype(str))
        safe_call(
            logger,
            f"{label} wordcloud",
            save_wordcloud_image,
            subset_text,
            out_dir / f"{label}_wordcloud.png",
            stopwords,
            settings,
        )


def _generate_aspect_clouds(aspect_df: pd.DataFrame, out_dir: Path, stopwords: set[str], settings: Settings) -> None:
    if aspect_df.empty:
        return
    logger = get_logger()
    rated_aspects = [aid for aid, col in get_aspect_rating_columns().items() if col]
    for aspect_id in rated_aspects:
        aspect_subset = aspect_df[aspect_df["aspect"] == aspect_id]
        for label in ("positive", "negative"):
            text = " ".join(
                aspect_subset.loc[aspect_subset["sentiment_label"] == label, "matched_sentence"].dropna().astype(str)
            )
            safe_call(
                logger,
                f"{aspect_id} {label} wordcloud",
                save_wordcloud_image,
                text,
                out_dir / f"{aspect_id}_{label}_wordcloud.png",
                stopwords,
                settings,
            )


def generate_all_wordclouds(
    df: pd.DataFrame,
    aspect_df: pd.DataFrame,
    settings: Settings,
    output_root: Path,
    text_column: str = "comment_clean",
) -> None:
    """Generate the full word-cloud set: per airline and for the market."""
    logger = get_logger()
    all_airlines = df["airline_name"].dropna().unique().tolist() if "airline_name" in df.columns else []
    stopwords = build_wordcloud_stopwords(all_airlines)

    market_dir = ensure_dir(output_root / "market")
    _generate_sentiment_clouds(df, text_column, market_dir, stopwords, settings)
    _generate_aspect_clouds(aspect_df, market_dir, stopwords, settings)
    logger.info("Market word clouds written to %s", market_dir)

    for airline, sub in df.groupby("airline_name"):
        airline_dir = ensure_dir(output_root / safe_slug(airline))
        _generate_sentiment_clouds(sub, text_column, airline_dir, stopwords, settings)
        aspect_sub = aspect_df[aspect_df["airline_name"] == airline] if not aspect_df.empty else aspect_df
        _generate_aspect_clouds(aspect_sub, airline_dir, stopwords, settings)
        logger.info("Word clouds written for %s -> %s", airline, airline_dir)
