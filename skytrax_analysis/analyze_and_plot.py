"""
Skytrax airline reviews — static chart export for research use.

Reads every *_reviews.xlsx file in --data-dir (comment, seat_comfort,
cabin_staff_service, food_and_beverages, inflight_entertainment,
ground_service, wifi_and_connectivity, value_for_money, type_of_traveller,
seat_type, date_flown) and writes a set of PNG figures to --out-dir:
word clouds + word-frequency bar charts, rating-dimension comparisons and
distributions, traveller/seat-class breakdowns, and date_flown time trends.

Usage:
    pip install -r requirements.txt
    python analyze_and_plot.py --data-dir "D:\\projects\\skytrax\\gandomayashi" --out-dir ./figures
"""
import argparse, glob, os, re
from collections import Counter

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from wordcloud import WordCloud, STOPWORDS

# ---------------------------------------------------------------- palette --
CAT_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7", "#e34948"]
SEQ_RAMP = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#2a78d6", "#1c5cab", "#104281", "#0d366b"]
DIV_CMAP = "RdBu_r"
TEXT_PRIMARY = "#0b0b0b"
TEXT_SECONDARY = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
SURFACE = "#fcfcfb"

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "font.family": "DejaVu Sans", "font.size": 11,
    "axes.edgecolor": GRID, "axes.labelcolor": TEXT_SECONDARY,
    "xtick.color": MUTED, "ytick.color": MUTED, "text.color": TEXT_PRIMARY,
    "axes.titleweight": "bold", "axes.titlesize": 13, "axes.titlecolor": TEXT_PRIMARY,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
    "axes.axisbelow": True,
})

RATING_COLS = [
    "seat_comfort", "cabin_staff_service", "food_and_beverages",
    "inflight_entertainment", "ground_service", "wifi_and_connectivity",
    "value_for_money",
]
RATING_LABELS = {
    "seat_comfort": "Seat Comfort", "cabin_staff_service": "Cabin Staff Service",
    "food_and_beverages": "Food & Beverages", "inflight_entertainment": "Inflight Entertainment",
    "ground_service": "Ground Service", "wifi_and_connectivity": "Wifi & Connectivity",
    "value_for_money": "Value For Money",
}

FILE_TO_AIRLINE = {
    "air_arabia_reviews.xlsx": "Air Arabia",
    "turkishairlines_reviews.xlsx": "Turkish Airlines",
    "austrianairlines_reviews.xlsx": "Austrian Airlines",
    "azerbaijanairlines_reviews.xlsx": "Azerbaijan Airlines",
    "corendonairlines_reviews.xlsx": "Corendon Airlines",
    "emirates_reviews.xlsx": "Emirates",
    "flydubai_reviews.xlsx": "flydubai",
    "lufthansa_reviews.xlsx": "Lufthansa",
    "omanair_reviews1.xlsx": "Oman Air",
    "qatarairways_reviews.xlsx": "Qatar Airways",
    "salamair_reviews.xlsx": "SalamAir",
    "sunexpress_reviews.xlsx": "SunExpress",
}

EXTRA_STOPWORDS = set(STOPWORDS) | {
    "flight", "flights", "airline", "airlines", "air", "would", "us", "one",
    "even", "also", "get", "got", "im", "ive", "did", "didnt", "dont",
    "will", "could", "asked", "told", "said", "back", "time", "still",
    "verified", "trip", "review", "really", "much", "since", "went",
    "however", "well", "way", "going", "take", "took", "make", "made",
}
WORD_RE = re.compile(r"[a-zA-Z']+")


def derive_airline_name(filename):
    base = re.sub(r"\.xlsx$", "", filename, flags=re.I)
    base = re.sub(r"_reviews?\d*$", "", base, flags=re.I)
    return base.replace("_", " ").replace("-", " ").title()


def load_all(data_dir):
    # Map each resolved airline name to its most-recently-modified matching
    # file, so a re-uploaded/duplicate copy of the same airline's file never
    # gets counted twice.
    by_airline = {}
    for path in glob.glob(os.path.join(data_dir, "*.xlsx")):
        fname = os.path.basename(path)
        airline = next((v for k, v in FILE_TO_AIRLINE.items()
                         if fname.lower() == k.lower() or fname.lower().endswith("-" + k.lower())), None)
        if airline is None:
            airline = derive_airline_name(fname)
        prev = by_airline.get(airline)
        if prev is None or os.path.getmtime(path) > os.path.getmtime(prev):
            by_airline[airline] = path

    frames = []
    for airline, path in by_airline.items():
        df = pd.read_excel(path)
        df["airline"] = airline
        frames.append(df)
    if not frames:
        raise SystemExit(f"No .xlsx files found in {data_dir}")
    return pd.concat(frames, ignore_index=True)


def clean_comment(text):
    if not isinstance(text, str):
        return ""
    return re.sub(r"^(✅\s*Trip Verified|Not Verified|❎\s*Not Verified)\s*\|", "", text.strip()).strip()


def parse_date_flown(s):
    if not isinstance(s, str) or not s.strip():
        return pd.NaT
    try:
        return pd.to_datetime(s.strip(), format="%B %Y")
    except Exception:
        return pd.NaT


def tokenize(text):
    words = WORD_RE.findall(text.lower())
    return [w for w in words if len(w) > 2 and w not in EXTRA_STOPWORDS]


def savefig(fig, out_dir, name, dpi=160):
    path = os.path.join(out_dir, name)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print("  wrote", name)


def airlines_by_volume(df):
    return df["airline"].value_counts().index.tolist()


# ============================================================ 1. COMMENTS =
def plot_comments(df, out_dir):
    print("Comment / word-frequency figures")
    df = df.copy()
    df["comment_clean"] = df["comment"].apply(clean_comment)

    all_tokens = [w for t in df["comment_clean"] for w in tokenize(t)]
    overall_freq = Counter(all_tokens)

    wc = WordCloud(width=1600, height=800, background_color=SURFACE, colormap="viridis",
                    max_words=150, prefer_horizontal=0.92, relative_scaling=0.4,
                    random_state=42).generate_from_frequencies(overall_freq)
    fig, ax = plt.subplots(figsize=(14, 7))
    ax.imshow(wc, interpolation="bilinear"); ax.axis("off")
    ax.set_title("Word Cloud — All Reviews (all airlines)", pad=14)
    savefig(fig, out_dir, "01_wordcloud_overall.png")

    top30 = overall_freq.most_common(30)[::-1]
    fig, ax = plt.subplots(figsize=(9, 10))
    labels, values = zip(*top30)
    ax.barh(labels, values, color=CAT_COLORS[0], height=0.65)
    for i, v in enumerate(values):
        ax.text(v, i, f" {v:,}", va="center", fontsize=9, color=TEXT_SECONDARY)
    ax.set_title("Top 30 Most Frequent Words in Comments (all airlines)")
    ax.set_xlabel("Occurrences"); ax.grid(axis="y", visible=False)
    savefig(fig, out_dir, "02_top_words_overall_bar.png")

    airlines = airlines_by_volume(df)
    ncols, nrows = 4, int(np.ceil(len(airlines) / 4))
    fig, axes = plt.subplots(nrows, ncols, figsize=(18, 4.4 * nrows))
    axes = axes.flatten()
    for i, airline in enumerate(airlines):
        sub = df[df.airline == airline]
        toks = [w for t in sub["comment_clean"] for w in tokenize(t)]
        freq = Counter(toks)
        ax = axes[i]
        if freq:
            wc = WordCloud(width=700, height=420, background_color=SURFACE, colormap="viridis",
                            max_words=80, prefer_horizontal=0.92, relative_scaling=0.4,
                            random_state=42).generate_from_frequencies(freq)
            ax.imshow(wc, interpolation="bilinear")
        ax.axis("off")
        ax.set_title(f"{airline}  (n={len(sub):,})", fontsize=11)
    for j in range(len(airlines), len(axes)):
        axes[j].axis("off")
    fig.suptitle("Word Clouds by Airline", fontsize=15, y=1.01)
    fig.tight_layout()
    savefig(fig, out_dir, "03_wordclouds_by_airline_grid.png")

    ncols, nrows = 3, int(np.ceil(len(airlines) / 3))
    fig, axes = plt.subplots(nrows, ncols, figsize=(16, 3.6 * nrows))
    axes = axes.flatten()
    for i, airline in enumerate(airlines):
        sub = df[df.airline == airline]
        toks = [w for t in sub["comment_clean"] for w in tokenize(t)]
        freq = Counter(toks).most_common(10)[::-1]
        ax = axes[i]
        if freq:
            labels, values = zip(*freq)
            ax.barh(labels, values, color=CAT_COLORS[i % len(CAT_COLORS)], height=0.65)
        ax.set_title(airline, fontsize=11)
        ax.tick_params(labelsize=8.5)
        ax.grid(axis="y", visible=False)
    for j in range(len(airlines), len(axes)):
        axes[j].axis("off")
    fig.suptitle("Top 10 Words by Airline", fontsize=15, y=1.01)
    fig.tight_layout()
    savefig(fig, out_dir, "04_top_words_by_airline_grid.png")


# ============================================================ 2. RATINGS ==
def plot_ratings(df, out_dir):
    print("Rating-dimension figures")
    overall_score = df[RATING_COLS].mean(axis=1)
    df = df.assign(overall_score=overall_score)

    ranking = df.groupby("airline")["overall_score"].mean().sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(ranking.index[::-1], ranking.values[::-1], color=CAT_COLORS[1], height=0.6)
    for i, v in enumerate(ranking.values[::-1]):
        ax.text(v, i, f" {v:.2f}", va="center", fontsize=9.5, color=TEXT_SECONDARY)
    ax.set_xlim(0, 5)
    ax.set_title("Airlines Ranked by Overall Score (mean of 7 rating dimensions)")
    ax.set_xlabel("Average score (1–5)"); ax.grid(axis="y", visible=False)
    savefig(fig, out_dir, "05_overall_score_ranking.png")

    sorted_airlines = ranking.index.tolist()
    heat = pd.DataFrame({c: df.groupby("airline")[c].mean() for c in RATING_COLS}).loc[sorted_airlines]
    fig, ax = plt.subplots(figsize=(9, 7))
    im = ax.imshow(heat.values, cmap="Blues", vmin=1, vmax=5, aspect="auto")
    ax.set_xticks(range(len(RATING_COLS))); ax.set_xticklabels([RATING_LABELS[c] for c in RATING_COLS], rotation=35, ha="right")
    ax.set_yticks(range(len(sorted_airlines))); ax.set_yticklabels(sorted_airlines)
    for i in range(heat.shape[0]):
        for j in range(heat.shape[1]):
            v = heat.values[i, j]
            ax.text(j, i, f"{v:.1f}", ha="center", va="center",
                    color="white" if v > 3.1 else TEXT_PRIMARY, fontsize=9)
    ax.grid(False)
    fig.colorbar(im, ax=ax, label="Average rating (1–5)", shrink=0.8)
    ax.set_title("Rating Dimensions by Airline (heatmap)")
    savefig(fig, out_dir, "06_rating_heatmap_by_airline.png")

    fig, axes = plt.subplots(3, 3, figsize=(14, 11))
    axes = axes.flatten()
    for i, col in enumerate(RATING_COLS):
        vc = df[col].value_counts().reindex([1, 2, 3, 4, 5], fill_value=0)
        ax = axes[i]
        ax.bar(vc.index.astype(str), vc.values, color=[SEQ_RAMP[1], SEQ_RAMP[3], SEQ_RAMP[4], SEQ_RAMP[6], SEQ_RAMP[7]])
        for x, v in zip(vc.index.astype(str), vc.values):
            ax.text(x, v, f"{v:,}", ha="center", va="bottom", fontsize=8.5, color=TEXT_SECONDARY)
        ax.set_title(RATING_LABELS[col], fontsize=11.5)
        ax.set_xlabel("Rating"); ax.grid(axis="x", visible=False)
    for j in range(len(RATING_COLS), len(axes)):
        axes[j].axis("off")
    fig.suptitle("Rating Distributions (1–5), all airlines combined", fontsize=15, y=1.02)
    fig.tight_layout()
    savefig(fig, out_dir, "07_rating_distributions_grid.png")

    corr = df[RATING_COLS].corr()
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(corr.values, cmap=DIV_CMAP, vmin=-1, vmax=1)
    labels = [RATING_LABELS[c] for c in RATING_COLS]
    ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, rotation=35, ha="right")
    ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels)
    for i in range(corr.shape[0]):
        for j in range(corr.shape[1]):
            v = corr.values[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                    color="white" if abs(v) > 0.6 else TEXT_PRIMARY, fontsize=9)
    ax.grid(False)
    fig.colorbar(im, ax=ax, label="Pearson correlation", shrink=0.8)
    ax.set_title("Correlation Between Rating Dimensions")
    savefig(fig, out_dir, "08_rating_correlation_heatmap.png")

    counts = df["airline"].value_counts()
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(counts.index[::-1], counts.values[::-1], color=CAT_COLORS[0], height=0.6)
    for i, v in enumerate(counts.values[::-1]):
        ax.text(v, i, f" {v:,}", va="center", fontsize=9.5, color=TEXT_SECONDARY)
    ax.set_title("Number of Reviews per Airline")
    ax.set_xlabel("Reviews"); ax.grid(axis="y", visible=False)
    savefig(fig, out_dir, "09_review_counts_by_airline.png")


# ========================================================== 3. SEGMENTS ===
def plot_segments(df, out_dir):
    print("Traveller-type / seat-class figures")
    overall_score = df[RATING_COLS].mean(axis=1)
    df = df.assign(overall_score=overall_score)

    for col, fname_prefix, title in [
        ("type_of_traveller", "10_traveller_type", "Type of Traveller"),
        ("seat_type", "12_seat_type", "Seat / Cabin Class"),
    ]:
        counts = df[col].value_counts()
        fig, ax = plt.subplots(figsize=(7, 4.5))
        ax.bar(counts.index, counts.values, color=CAT_COLORS[3])
        for x, v in zip(counts.index, counts.values):
            ax.text(x, v, f"{v:,}", ha="center", va="bottom", fontsize=9.5, color=TEXT_SECONDARY)
        ax.set_title(f"Review Count by {title}")
        ax.grid(axis="x", visible=False)
        savefig(fig, out_dir, f"{fname_prefix}_counts.png")

        cats = counts.index.tolist()
        heat = pd.DataFrame({c: df.groupby(col)[c].mean() for c in RATING_COLS + ["overall_score"]}).loc[cats]
        heat_labels = [RATING_LABELS.get(c, "Overall Score") for c in heat.columns]
        fig, ax = plt.subplots(figsize=(9, 0.9 * len(cats) + 2))
        im = ax.imshow(heat.values, cmap="Blues", vmin=1, vmax=5, aspect="auto")
        ax.set_xticks(range(len(heat_labels))); ax.set_xticklabels(heat_labels, rotation=35, ha="right")
        ax.set_yticks(range(len(cats))); ax.set_yticklabels(cats)
        for i in range(heat.shape[0]):
            for j in range(heat.shape[1]):
                v = heat.values[i, j]
                ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                        color="white" if v > 3.1 else TEXT_PRIMARY, fontsize=9)
        ax.grid(False)
        fig.colorbar(im, ax=ax, label="Average rating (1–5)", shrink=0.8)
        ax.set_title(f"Average Ratings by {title}")
        savefig(fig, out_dir, f"{fname_prefix}_avg_ratings_heatmap.png")

    airlines = airlines_by_volume(df)
    for col, fname, title in [
        ("seat_type", "11_seat_type_share_by_airline.png", "Seat Class Share by Airline"),
        ("type_of_traveller", "13_traveller_type_share_by_airline.png", "Traveller Type Share by Airline"),
    ]:
        cats = df[col].value_counts().index.tolist()
        share = pd.crosstab(df["airline"], df[col], normalize="index").reindex(airlines)[cats] * 100
        fig, ax = plt.subplots(figsize=(10, 0.5 * len(airlines) + 2))
        left = np.zeros(len(airlines))
        for i, cat in enumerate(cats):
            vals = share[cat].values
            ax.barh(airlines, vals, left=left, color=CAT_COLORS[i % len(CAT_COLORS)], label=cat, height=0.62)
            left += vals
        ax.set_xlim(0, 100)
        ax.set_xlabel("Share of reviews (%)")
        ax.set_title(title)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=len(cats), frameon=False)
        ax.grid(axis="y", visible=False)
        ax.invert_yaxis()
        savefig(fig, out_dir, fname)


# ============================================================ 4. TRENDS ===
def plot_trends(df, out_dir):
    print("Time-trend figures (date_flown)")
    df = df.copy()
    df["date_flown_parsed"] = df["date_flown"].apply(parse_date_flown)
    df["overall_score"] = df[RATING_COLS].mean(axis=1)
    df["month"] = df["date_flown_parsed"].dt.to_period("M")
    valid = df.dropna(subset=["month"]).copy()
    valid["month_ts"] = valid["month"].dt.to_timestamp()

    monthly = valid.groupby("month_ts").agg(count=("overall_score", "size"), avg=("overall_score", "mean")).sort_index()

    fig, ax = plt.subplots(figsize=(13, 5))
    ax.plot(monthly.index, monthly["count"], color=CAT_COLORS[0], linewidth=1.6)
    ax.set_title("Review Volume Over Time (by date_flown, all airlines)")
    ax.set_ylabel("Reviews per month")
    savefig(fig, out_dir, "14_time_trend_review_volume.png")

    rolling = monthly["avg"].rolling(3, min_periods=1).mean()
    fig, ax = plt.subplots(figsize=(13, 5))
    ax.plot(monthly.index, monthly["avg"], color=CAT_COLORS[1], linewidth=1, alpha=0.35, label="Monthly average")
    ax.plot(monthly.index, rolling, color=CAT_COLORS[1], linewidth=2.2, label="3-month rolling average")
    ax.set_ylim(1, 5)
    ax.set_title("Overall Score Trend Over Time (all airlines)")
    ax.set_ylabel("Average score (1–5)")
    ax.legend(frameon=False)
    savefig(fig, out_dir, "15_time_trend_overall_score.png")

    fig, axes = plt.subplots(4, 2, figsize=(14, 15))
    axes = axes.flatten()
    for i, col in enumerate(RATING_COLS):
        g = valid.groupby("month_ts")[col].mean().sort_index()
        roll = g.rolling(3, min_periods=1).mean()
        ax = axes[i]
        ax.plot(g.index, g.values, color=CAT_COLORS[2], linewidth=0.9, alpha=0.35)
        ax.plot(g.index, roll.values, color=CAT_COLORS[2], linewidth=2)
        ax.set_ylim(1, 5)
        ax.set_title(RATING_LABELS[col], fontsize=11.5)
    axes[-1].axis("off")
    fig.suptitle("Rating Dimensions Over Time (raw monthly + 3-month rolling average)", fontsize=15, y=1.01)
    fig.tight_layout()
    savefig(fig, out_dir, "16_time_trend_by_metric_grid.png")

    top_airlines = airlines_by_volume(df)[:8]
    fig, ax = plt.subplots(figsize=(13, 6.5))
    for i, airline in enumerate(top_airlines):
        sub = valid[valid.airline == airline]
        g = sub.groupby("month_ts")["overall_score"].mean().sort_index()
        roll = g.rolling(3, min_periods=1).mean()
        ax.plot(roll.index, roll.values, color=CAT_COLORS[i % len(CAT_COLORS)], linewidth=2, label=airline)
    ax.set_ylim(1, 5)
    ax.set_title("Overall Score Trend by Airline (top 8 by review volume, 3-month rolling average)")
    ax.set_ylabel("Average score (1–5)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=4, frameon=False)
    savefig(fig, out_dir, "17_time_trend_by_airline.png")

    valid["year"] = valid["month"].dt.year
    airlines = airlines_by_volume(df)
    pivot = valid.groupby(["airline", "year"]).size().unstack(fill_value=0).reindex(airlines)
    fig, ax = plt.subplots(figsize=(13, 0.55 * len(airlines) + 2))
    im = ax.imshow(pivot.values, cmap="Blues", aspect="auto")
    ax.set_xticks(range(len(pivot.columns))); ax.set_xticklabels(pivot.columns, rotation=45, ha="right")
    ax.set_yticks(range(len(pivot.index))); ax.set_yticklabels(pivot.index)
    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            v = pivot.values[i, j]
            if v > 0:
                ax.text(j, i, f"{v}", ha="center", va="center", fontsize=8,
                        color="white" if v > pivot.values.max() * 0.55 else TEXT_PRIMARY)
    ax.grid(False)
    fig.colorbar(im, ax=ax, label="Reviews", shrink=0.8)
    ax.set_title("Review Coverage by Airline and Year")
    savefig(fig, out_dir, "18_review_coverage_heatmap.png")


def main():
    parser = argparse.ArgumentParser(description="Export static analysis charts for Skytrax airline reviews.")
    parser.add_argument("--data-dir", default=".", help="Directory containing the airline *_reviews.xlsx files")
    parser.add_argument("--out-dir", default="./figures", help="Directory to write PNG figures into")
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    df = load_all(args.data_dir)
    print(f"Loaded {len(df):,} reviews across {df['airline'].nunique()} airlines\n")

    plot_comments(df, args.out_dir)
    plot_ratings(df, args.out_dir)
    plot_segments(df, args.out_dir)
    plot_trends(df, args.out_dir)
    print(f"\nDone. Figures written to {os.path.abspath(args.out_dir)}")


if __name__ == "__main__":
    main()
