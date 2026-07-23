import pandas as pd
import numpy as np
import glob, os, re, json, base64, argparse
from io import BytesIO
from collections import Counter
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from wordcloud import WordCloud, STOPWORDS

# Known filename -> display-name mapping. Any .xlsx in the data dir whose
# name doesn't match one of these keys still gets picked up automatically
# (see derive_airline_name below), so new airline files just work.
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

def derive_airline_name(filename):
    base = re.sub(r"\.xlsx$", "", filename, flags=re.I)
    base = re.sub(r"_reviews?\d*$", "", base, flags=re.I)
    return base.replace("_", " ").replace("-", " ").title()

RATING_COLS = [
    "seat_comfort", "cabin_staff_service", "food_and_beverages",
    "inflight_entertainment", "ground_service", "wifi_and_connectivity",
    "value_for_money",
]
RATING_LABELS = {
    "seat_comfort": "Seat Comfort",
    "cabin_staff_service": "Cabin Staff Service",
    "food_and_beverages": "Food & Beverages",
    "inflight_entertainment": "Inflight Entertainment",
    "ground_service": "Ground Service",
    "wifi_and_connectivity": "Wifi & Connectivity",
    "value_for_money": "Value For Money",
}

def load_all(data_dir):
    all_xlsx = glob.glob(os.path.join(data_dir, "*.xlsx"))
    frames = []
    seen = set()
    for path in all_xlsx:
        fname = os.path.basename(path)
        airline = None
        for key, name in FILE_TO_AIRLINE.items():
            if fname.lower() == key.lower() or fname.lower().endswith("-" + key.lower()):
                airline = name
                break
        if airline is None:
            airline = derive_airline_name(fname)
        df = pd.read_excel(path)
        df["airline"] = airline
        frames.append(df)
        seen.add(fname)
    if not frames:
        raise SystemExit(f"No .xlsx files found in {data_dir}")
    full = pd.concat(frames, ignore_index=True)
    return full

def clean_comment(text):
    if not isinstance(text, str):
        return ""
    text = re.sub(r"^(✅\s*Trip Verified|Not Verified|❎\s*Not Verified)\s*\|", "", text.strip())
    return text.strip()

def parse_date_flown(s):
    if not isinstance(s, str) or not s.strip():
        return pd.NaT
    try:
        return pd.to_datetime(s.strip(), format="%B %Y")
    except Exception:
        return pd.NaT

EXTRA_STOPWORDS = set(STOPWORDS) | {
    "flight", "flights", "airline", "airlines", "air", "would", "us", "one",
    "even", "also", "get", "got", "im", "ive", "did", "didnt", "dont",
    "will", "could", "asked", "told", "said", "back", "time", "still",
    "verified", "trip", "review", "really", "much", "since", "went",
    "however", "well", "way", "going", "take", "took", "make", "made",
}

WORD_RE = re.compile(r"[a-zA-Z']+")

def tokenize(text):
    words = WORD_RE.findall(text.lower())
    return [w for w in words if len(w) > 2 and w not in EXTRA_STOPWORDS]

def fig_to_base64(fig, dpi=110):
    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode("ascii")

def make_wordcloud_b64(word_freq, width=760, height=380, colormap="viridis"):
    wc = WordCloud(
        width=width, height=height, background_color=None, mode="RGBA",
        colormap=colormap, max_words=120, prefer_horizontal=0.92,
        relative_scaling=0.4, random_state=42,
    ).generate_from_frequencies(word_freq)
    fig = plt.figure(figsize=(width/100, height/100), dpi=100)
    fig.patch.set_alpha(0.0)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(wc, interpolation="bilinear")
    ax.axis("off")
    return fig_to_base64(fig, dpi=100)

def main():
    parser = argparse.ArgumentParser(description="Analyze Skytrax airline review .xlsx files.")
    parser.add_argument("--data-dir", default=".", help="Directory containing the airline *_reviews.xlsx files")
    parser.add_argument("--out-dir", default="./out", help="Directory to write data.json into")
    args = parser.parse_args()

    global OUT_DIR
    OUT_DIR = args.out_dir
    os.makedirs(OUT_DIR, exist_ok=True)

    df = load_all(args.data_dir)
    print("Total rows:", len(df))
    df["comment_clean"] = df["comment"].apply(clean_comment)
    df["date_flown_parsed"] = df["date_flown"].apply(parse_date_flown)
    df["month"] = df["date_flown_parsed"].dt.to_period("M")
    df["overall_score"] = df[RATING_COLS].mean(axis=1)

    result = {}
    result["airlines"] = sorted(df["airline"].unique().tolist(), key=lambda a: -len(df[df.airline==a]))
    result["total_reviews"] = int(len(df))
    result["date_range"] = [
        str(df["date_flown_parsed"].min().date()) if df["date_flown_parsed"].notna().any() else None,
        str(df["date_flown_parsed"].max().date()) if df["date_flown_parsed"].notna().any() else None,
    ]

    # ---- per airline row counts ----
    result["review_counts"] = df["airline"].value_counts().to_dict()

    # ---- WORD FREQUENCY (overall) ----
    all_tokens = []
    for t in df["comment_clean"]:
        all_tokens.extend(tokenize(t))
    overall_freq = Counter(all_tokens)
    result["top_words_overall"] = overall_freq.most_common(30)

    # word cloud overall
    result["wordcloud_overall"] = make_wordcloud_b64(dict(overall_freq.most_common(150)))

    # ---- per airline top words + wordclouds ----
    per_airline_words = {}
    per_airline_wc = {}
    for airline in result["airlines"]:
        sub = df[df.airline == airline]
        toks = []
        for t in sub["comment_clean"]:
            toks.extend(tokenize(t))
        freq = Counter(toks)
        per_airline_words[airline] = freq.most_common(15)
        if freq:
            per_airline_wc[airline] = make_wordcloud_b64(dict(freq.most_common(100)), width=520, height=300)
    result["top_words_by_airline"] = per_airline_words
    result["wordcloud_by_airline"] = per_airline_wc

    # ---- RATING DIMENSIONS ----
    rating_avg_by_airline = {}
    for col in RATING_COLS:
        rating_avg_by_airline[col] = df.groupby("airline")[col].mean().round(2).to_dict()
    result["rating_avg_by_airline"] = rating_avg_by_airline

    rating_overall_avg = {col: round(float(df[col].mean()), 2) for col in RATING_COLS}
    result["rating_overall_avg"] = rating_overall_avg

    rating_distribution = {}
    for col in RATING_COLS:
        vc = df[col].value_counts().sort_index()
        rating_distribution[col] = {str(int(k)): int(v) for k, v in vc.items()}
    result["rating_distribution"] = rating_distribution

    # overall_score by airline (composite)
    result["overall_score_by_airline"] = df.groupby("airline")["overall_score"].mean().round(2).sort_values(ascending=False).to_dict()

    # ---- CATEGORICAL: type_of_traveller ----
    result["traveller_counts"] = df["type_of_traveller"].value_counts().to_dict()
    traveller_ratings = {}
    for col in RATING_COLS + ["overall_score"]:
        traveller_ratings[col] = df.groupby("type_of_traveller")[col].mean().round(2).to_dict()
    result["traveller_ratings"] = traveller_ratings

    # ---- CATEGORICAL: seat_type ----
    result["seat_type_counts"] = df["seat_type"].value_counts().to_dict()
    seat_ratings = {}
    for col in RATING_COLS + ["overall_score"]:
        seat_ratings[col] = df.groupby("seat_type")[col].mean().round(2).to_dict()
    result["seat_type_ratings"] = seat_ratings

    # cross tab: seat_type per airline (counts)
    result["seat_type_by_airline"] = (
        df.groupby(["airline", "seat_type"]).size().unstack(fill_value=0).to_dict(orient="index")
    )
    result["traveller_by_airline"] = (
        df.groupby(["airline", "type_of_traveller"]).size().unstack(fill_value=0).to_dict(orient="index")
    )

    # ---- TIME TRENDS ----
    valid = df.dropna(subset=["month"]).copy()
    valid["month_str"] = valid["month"].astype(str)

    # overall monthly volume + avg overall score (combined, all airlines)
    monthly_overall = valid.groupby("month_str").agg(
        count=("overall_score", "size"),
        avg_overall=("overall_score", "mean"),
    ).reset_index().sort_values("month_str")
    result["monthly_overall"] = {
        "months": monthly_overall["month_str"].tolist(),
        "count": monthly_overall["count"].tolist(),
        "avg_overall": monthly_overall["avg_overall"].round(2).tolist(),
    }

    # monthly avg per rating dimension (combined across airlines)
    monthly_by_metric = {}
    for col in RATING_COLS:
        g = valid.groupby("month_str")[col].mean().reset_index().sort_values("month_str")
        monthly_by_metric[col] = {
            "months": g["month_str"].tolist(),
            "avg": g[col].round(2).tolist(),
        }
    result["monthly_by_metric"] = monthly_by_metric

    # monthly avg overall score per airline (for top airlines by volume, to keep chart readable)
    top_airlines_by_volume = [a for a, _ in sorted(result["review_counts"].items(), key=lambda x: -x[1])]
    monthly_by_airline = {}
    for airline in top_airlines_by_volume:
        sub = valid[valid.airline == airline]
        g = sub.groupby("month_str")["overall_score"].mean().reset_index().sort_values("month_str")
        if len(g) >= 2:
            monthly_by_airline[airline] = {
                "months": g["month_str"].tolist(),
                "avg": g["overall_score"].round(2).tolist(),
            }
    result["monthly_by_airline"] = monthly_by_airline

    # yearly review volume by airline (coarser, more robust for sparse airlines)
    valid["year"] = valid["month"].dt.year
    yearly = valid.groupby(["airline", "year"]).size().unstack(fill_value=0)
    result["yearly_counts_by_airline"] = {str(k): {str(kk): int(vv) for kk, vv in v.items()} for k, v in yearly.to_dict(orient="index").items()}

    def clean_nan(obj):
        if isinstance(obj, dict):
            return {k: clean_nan(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [clean_nan(v) for v in obj]
        if isinstance(obj, float) and np.isnan(obj):
            return None
        return obj

    result = clean_nan(result)

    with open(os.path.join(OUT_DIR, "data.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, allow_nan=False)

    print("Done. JSON size (KB):", os.path.getsize(os.path.join(OUT_DIR, "data.json")) / 1024)
    print("Airlines:", result["airlines"])
    print("Review counts:", result["review_counts"])

if __name__ == "__main__":
    main()
