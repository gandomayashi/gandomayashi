"""
Competitor analysis for Iranian domestic-flight airlines.

Consumes the CSVs produced by extract_pdf_tables.py (annual 1403-vs-1402
comparison tables: flights, passengers, cargo, mail, airport coverage) and
produces:

  - a cross-metric benchmark table (rank/share per competitor per metric)
  - market concentration (HHI) for 1402 vs 1403
  - growth leader/laggard rankings
  - a growth-vs-share positioning chart (quadrant view) per metric
  - a share-shift ("who gained/lost share") chart per metric

It also supports a *monthly* time series, if you have one (the brief
mentions this section exists as a time series too): point
`monthly_csv` at a long-format CSV with columns
    date, company_en, metric, value
(one row per company per month per metric -- flights/passengers/cargo_tons/
mail_tons/airports) and the trend functions will compute month-by-month
market share, rank movement, and growth momentum per competitor.

Usage:
    python competitor_analysis.py --data-dir data/raw --out output \
        --own-company "Mahan Air" [--monthly-csv path/to/monthly.csv]
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Okabe-Ito: a colorblind-safe qualitative palette, used in fixed order.
PALETTE = ["#E69F00", "#56B4E9", "#009E73", "#F0E442",
           "#0072B2", "#D55E00", "#CC79A7"]
HIGHLIGHT = "#D55E00"   # own company
MUTED = "#9AA5B1"       # everyone else
GRID = "#D9DEE4"

METRICS = {
    "flights": {"file": "table_4-1-2_flights_yoy.csv", "count_col": "flights",
                "label": "Domestic Flights"},
    "passengers": {"file": "table_5-1-2_passengers_yoy.csv", "count_col": "passengers",
                   "label": "Domestic Passengers"},
    "cargo_tons": {"file": "table_6-1-2_cargo_yoy.csv", "count_col": "cargo_tons",
                   "label": "Cargo Tonnage"},
    "mail_tons": {"file": "table_7-1-2_mail_yoy.csv", "count_col": "mail_tons",
                  "label": "Mail Tonnage"},
    "airports": {"file": "table_8-1-2_airport_coverage.csv", "count_col": "airports",
                 "label": "Airport Network Coverage"},
}


# --------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------

def load_yoy_tables(data_dir):
    """Load every 1403-vs-1402 comparison table into a dict keyed by metric.

    The airport-coverage table (8-1-2) has no share_*_pct columns in the
    source PDF -- "market share of airports served" isn't a concept the
    yearbook reports. We derive one (each airline's airport count as a % of
    the sum of all airlines' airport counts) so it can flow through the same
    share-based charts as the other metrics; airports can be served by
    multiple carriers, so treat this as "share of network footprint", not a
    literal market share.
    """
    data_dir = Path(data_dir)
    tables = {}
    for metric, spec in METRICS.items():
        path = data_dir / spec["file"]
        if not path.exists():
            continue
        df = pd.read_csv(path)
        count_col = spec["count_col"]
        if "share_1403_pct" not in df.columns:
            for year in ("1402", "1403"):
                col = f"{count_col}_{year}"
                df[f"share_{year}_pct"] = (
                    pd.to_numeric(df[col], errors="coerce")
                    / pd.to_numeric(df[col], errors="coerce").sum() * 100
                )
        tables[metric] = df
    return tables


# --------------------------------------------------------------------------
# Cross-metric benchmark
# --------------------------------------------------------------------------

def build_benchmark(tables):
    """One row per airline, with rank + share in every metric it's present
    in. Airlines absent from a metric's table (e.g. most carriers don't fly
    mail) simply get NaN for that metric -- itself a useful signal of how
    diversified a competitor's business is."""
    merged = None
    for metric, spec in METRICS.items():
        if metric not in tables:
            continue
        df = tables[metric][["company_en", "rank_1403", "share_1403_pct", "growth_pct"]].copy()
        df = df.rename(columns={
            "rank_1403": f"{metric}_rank",
            "share_1403_pct": f"{metric}_share_pct",
            "growth_pct": f"{metric}_growth_pct",
        })
        merged = df if merged is None else merged.merge(df, on="company_en", how="outer")
    merged["metrics_present"] = merged[[c for c in merged.columns if c.endswith("_rank")]].notna().sum(axis=1)
    return merged.sort_values("passengers_rank", na_position="last").reset_index(drop=True)


# --------------------------------------------------------------------------
# Market concentration
# --------------------------------------------------------------------------

def herfindahl_index(df, share_col="share_1403_pct"):
    """HHI on a 0-10,000 scale (shares in percent, squared and summed).
    <1500 fragmented, 1500-2500 moderately concentrated, >2500 concentrated."""
    shares = pd.to_numeric(df[share_col], errors="coerce").dropna()
    return float((shares ** 2).sum())


def concentration_summary(tables):
    rows = []
    for metric, df in tables.items():
        if "share_1403_pct" not in df.columns:
            continue
        hhi_1403 = herfindahl_index(df, "share_1403_pct")
        hhi_1402 = herfindahl_index(df, "share_1402_pct")
        rows.append({
            "metric": metric, "hhi_1402": round(hhi_1402, 1),
            "hhi_1403": round(hhi_1403, 1), "hhi_change": round(hhi_1403 - hhi_1402, 1),
        })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# Growth leaders / laggards
# --------------------------------------------------------------------------

def growth_leaders(df, n=5, min_share_pct=1.0):
    """Top-N by YoY growth, restricted to competitors with a non-trivial
    current share (excludes explosive % growth off a near-zero base)."""
    d = df.copy()
    d["growth_pct"] = pd.to_numeric(d["growth_pct"], errors="coerce")
    d = d[pd.to_numeric(d["share_1403_pct"], errors="coerce") >= min_share_pct]
    return d.sort_values("growth_pct", ascending=False).head(n)


def growth_laggards(df, n=5, min_share_pct=1.0):
    d = df.copy()
    d["growth_pct"] = pd.to_numeric(d["growth_pct"], errors="coerce")
    d = d[pd.to_numeric(d["share_1403_pct"], errors="coerce") >= min_share_pct]
    return d.sort_values("growth_pct", ascending=True).head(n)


# --------------------------------------------------------------------------
# Charts
# --------------------------------------------------------------------------

def _declutter_y(values, min_gap):
    """Nudge a set of y-positions apart just enough to avoid label overlap,
    preserving rank order (greedy top-down pass, then bottom-up to undo any
    push that went too far). Returns adjusted positions in the same order
    as `values`."""
    values = np.asarray(values, dtype=float)
    order = np.argsort(-values)
    adj = values[order].copy()
    for i in range(1, len(adj)):
        if adj[i - 1] - adj[i] < min_gap:
            adj[i] = adj[i - 1] - min_gap
    for i in range(len(adj) - 2, -1, -1):
        if adj[i] - adj[i + 1] < min_gap:
            adj[i] = adj[i + 1] + min_gap
    result = np.empty_like(adj)
    result[order] = adj
    return result


def _outlier_fence(values, k=3.0):
    """Tukey far-outlier fence: (low, high) bounds beyond which a value is
    treated as a chart-breaking outlier rather than clipped/zoomed to."""
    q1, q3 = np.percentile(values, [25, 75])
    iqr = q3 - q1
    return q1 - k * iqr, q3 + k * iqr


def _style_axes(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(GRID)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors="#4B5563")
    ax.grid(axis="y", color=GRID, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)


def plot_market_share_bar(df, metric_label, out_path, own_company=None, top_n=15):
    d = df.sort_values("share_1403_pct", ascending=False).head(top_n)
    colors = [HIGHLIGHT if c == own_company else MUTED for c in d["company_en"]]
    fig, ax = plt.subplots(figsize=(9, 6))
    bars = ax.barh(d["company_en"][::-1], d["share_1403_pct"][::-1],
                    color=colors[::-1], zorder=3)
    for bar, val in zip(bars, d["share_1403_pct"][::-1]):
        ax.text(bar.get_width() + 0.15, bar.get_y() + bar.get_height() / 2,
                 f"{val:.1f}%", va="center", fontsize=9, color="#374151")
    ax.set_xlabel("Market share, 1403 (%)")
    ax.set_title(f"{metric_label} -- Market Share by Airline (1403)", loc="left",
                 fontsize=13, fontweight="bold")
    _style_axes(ax)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_growth_vs_share(df, metric_label, out_path, own_company=None, label_top_n=10):
    """Growth-share positioning: x = YoY growth %, y = current share %,
    reference lines at the median split the field into four quadrants.

    Two decluttering moves keep this readable with ~20 competitors on one
    chart: (1) far outliers (explosive % growth off a near-zero prior-year
    base) are pinned to the right edge with a distinct marker and their real
    value in the label, rather than stretching the axis to fit them; (2)
    only the top-N competitors by share (plus own_company and any outliers)
    get a direct label -- every point does not get a number, per the
    "selective direct labels" rule."""
    d = df.copy()
    d["growth_pct"] = pd.to_numeric(d["growth_pct"], errors="coerce")
    d["share_1403_pct"] = pd.to_numeric(d["share_1403_pct"], errors="coerce")
    d = d.dropna(subset=["growth_pct", "share_1403_pct"])
    if d.empty:
        return
    gx, gy = d["growth_pct"].median(), d["share_1403_pct"].median()

    if len(d) < 5:
        # too few points for a meaningful outlier fence -- just fit the data
        fence_hi = d["growth_pct"].max()
    else:
        _, fence_hi = _outlier_fence(d["growth_pct"], k=3.0)
        fence_hi = max(fence_hi, gx + 20)  # keep a sane minimum plot width
    d["off_scale"] = d["growth_pct"] > fence_hi
    d["x_plot"] = np.minimum(d["growth_pct"], fence_hi)
    xlim_hi = fence_hi * 1.12

    d = d.sort_values("share_1403_pct", ascending=False).reset_index(drop=True)
    d["is_own"] = d["company_en"] == own_company
    d["labeled"] = (d.index < label_top_n) | d["off_scale"] | d["is_own"]

    labeled = d[d["labeled"]].copy()
    labeled["y_label"] = _declutter_y(
        labeled["share_1403_pct"], min_gap=(labeled["share_1403_pct"].max() * 0.07 + 0.2))

    fig, ax = plt.subplots(figsize=(9.5, 7.5))
    for _, row in d.iterrows():
        color = HIGHLIGHT if row["is_own"] else MUTED
        size = 60 + row["share_1403_pct"] * 40
        marker = "^" if row["off_scale"] else "o"
        ax.scatter(row["x_plot"], row["share_1403_pct"], s=size, color=color,
                   alpha=0.9 if row["is_own"] else (0.75 if row["labeled"] else 0.4),
                   zorder=3, marker=marker, edgecolor="white", linewidth=0.8)
    for _, row in labeled.iterrows():
        label = row["company_en"]
        if row["off_scale"]:
            label += f" (+{row['growth_pct']:.0f}%)"
        ax.annotate(label,
                    xy=(row["x_plot"], row["share_1403_pct"]),
                    xytext=(row["x_plot"] + xlim_hi * 0.02, row["y_label"]),
                    fontsize=8, color="#374151" if not row["is_own"] else HIGHLIGHT,
                    fontweight="bold" if row["is_own"] else "normal", va="center",
                    arrowprops=dict(arrowstyle="-", color=GRID, linewidth=0.7,
                                     shrinkA=2, shrinkB=2))

    ax.axvline(gx, color=GRID, linewidth=1, zorder=1)
    ax.axhline(gy, color=GRID, linewidth=1, zorder=1)
    ax.set_xlim(min(d["x_plot"].min(), gx) - xlim_hi * 0.08, xlim_hi * 1.22)
    ax.set_xlabel("YoY growth, 1403 vs 1402 (%)")
    ax.set_ylabel("Market share, 1403 (%)")
    ax.set_title(f"{metric_label} -- Growth vs. Share Positioning", loc="left",
                 fontsize=13, fontweight="bold")
    n_unlabeled = (~d["labeled"]).sum()
    footnote = f"Top {label_top_n} by share labeled"
    if d["off_scale"].any():
        footnote += "; ^ = off-scale (true % in label)"
    if n_unlabeled:
        footnote += f"; {n_unlabeled} smaller carriers shown unlabeled"
    ax.text(0.0, -0.12, footnote, transform=ax.transAxes, fontsize=8, color="#6B7280")
    _style_axes(ax)
    ax.grid(axis="x", color=GRID, linewidth=0.8, zorder=0)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_share_shift(df, metric_label, out_path, own_company=None, top_n=15):
    """Slope chart: share in 1402 -> share in 1403, one line per airline."""
    d = df.copy()
    for col in ("share_1402_pct", "share_1403_pct"):
        d[col] = pd.to_numeric(d[col], errors="coerce")
    d = d.dropna(subset=["share_1402_pct", "share_1403_pct"])
    d = d.sort_values("share_1403_pct", ascending=False).head(top_n).reset_index(drop=True)
    d["is_own"] = d["company_en"] == own_company
    # Direct-label only the largest few plus own_company; with many airlines
    # clustered within a couple of share points of each other, labeling every
    # line forces labels far from their own point and the leader lines
    # tangle with the slope lines. Fewer labels stays legible.
    label_top_n = min(8, top_n)
    d["labeled"] = (d.index < label_top_n) | d["is_own"]

    labeled = d[d["labeled"]].copy()
    labeled["y_label"] = _declutter_y(
        labeled["share_1403_pct"], min_gap=(labeled["share_1403_pct"].max() * 0.06 + 0.15))

    fig, ax = plt.subplots(figsize=(7.5, 8))
    for _, row in d.iterrows():
        color = HIGHLIGHT if row["is_own"] else MUTED
        ax.plot([0, 1], [row["share_1402_pct"], row["share_1403_pct"]],
                 color=color, linewidth=2.2 if row["is_own"] else 1.3,
                 alpha=1 if row["is_own"] else (0.7 if row["labeled"] else 0.35),
                 zorder=3 if row["labeled"] else 2, marker="o", markersize=4)
    for _, row in labeled.iterrows():
        ax.annotate(row["company_en"], xy=(1, row["share_1403_pct"]),
                    xytext=(1.04, row["y_label"]), fontsize=8, va="center",
                    color="#374151" if not row["is_own"] else HIGHLIGHT,
                    fontweight="bold" if row["is_own"] else "normal",
                    arrowprops=dict(arrowstyle="-", color=GRID, linewidth=0.7,
                                     shrinkA=2, shrinkB=2))
    n_unlabeled = (~d["labeled"]).sum()
    if n_unlabeled:
        ax.text(0.0, -0.06,
                f"Top {label_top_n} by 1403 share labeled; {n_unlabeled} more shown unlabeled",
                transform=ax.transAxes, fontsize=8, color="#6B7280")
    ax.set_xlim(-0.15, 1.5)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["1402", "1403"])
    ax.set_ylabel("Market share (%)")
    ax.set_title(f"{metric_label} -- Share Shift, 1402 -> 1403", loc="left",
                 fontsize=13, fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(GRID)
    ax.spines["bottom"].set_visible(False)
    ax.grid(axis="y", color=GRID, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


# --------------------------------------------------------------------------
# Monthly time series (optional -- for a per-company monthly file you
# already have, in addition to this PDF's annual tables)
# --------------------------------------------------------------------------

def load_monthly_company_timeseries(path):
    """Expected schema: long format with columns
        date (parseable), company_en, metric, value
    One row per company per month per metric (e.g. metric='passengers')."""
    df = pd.read_csv(path, parse_dates=["date"])
    required = {"date", "company_en", "metric", "value"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"monthly CSV is missing columns: {sorted(missing)}. "
                          f"Expected: date, company_en, metric, value")
    return df


def monthly_market_share(df_ts, metric):
    """Pivot to date x company market share (%), computed within each date."""
    d = df_ts[df_ts["metric"] == metric].copy()
    totals = d.groupby("date")["value"].transform("sum")
    d["share_pct"] = d["value"] / totals * 100
    return d.pivot(index="date", columns="company_en", values="share_pct").sort_index()


def monthly_rank_trend(df_ts, metric):
    """Pivot to date x company rank (1 = largest that month)."""
    d = df_ts[df_ts["metric"] == metric].copy()
    d["rank"] = d.groupby("date")["value"].rank(ascending=False, method="min")
    return d.pivot(index="date", columns="company_en", values="rank").sort_index()


def plot_share_trend(df_ts, metric, out_path, own_company=None, top_n=6):
    share = monthly_market_share(df_ts, metric)
    latest = share.iloc[-1].sort_values(ascending=False)
    top_companies = list(latest.head(top_n).index)
    if own_company and own_company not in top_companies:
        top_companies.append(own_company)

    fig, ax = plt.subplots(figsize=(10, 6))
    other = share.drop(columns=[c for c in top_companies if c in share.columns])
    if not other.empty:
        ax.plot(other.index, other.sum(axis=1), color=GRID, linewidth=1.5,
                 linestyle="--", label="Other", zorder=2)

    palette_iter = iter(PALETTE)
    for company in top_companies:
        if company not in share.columns:
            continue
        is_own = company == own_company
        color = HIGHLIGHT if is_own else next(palette_iter, MUTED)
        ax.plot(share.index, share[company], color=color,
                 linewidth=2.4 if is_own else 1.8,
                 label=company, zorder=3 if is_own else 2, marker="o", markersize=3)

    ax.set_ylabel("Market share (%)")
    ax.set_title(f"{METRICS.get(metric, {}).get('label', metric)} -- Monthly Market Share Trend",
                 loc="left", fontsize=13, fontweight="bold")
    _style_axes(ax)
    ax.legend(frameon=False, fontsize=8, ncol=2, loc="upper left", bbox_to_anchor=(0, -0.12))
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def momentum(df_ts, metric, window=3):
    """Month-over-month % change and a rolling average, per company --
    flags which competitors are accelerating or decelerating right now."""
    d = df_ts[df_ts["metric"] == metric].copy().sort_values(["company_en", "date"])
    d["mom_pct"] = d.groupby("company_en")["value"].pct_change() * 100
    d["mom_rolling_avg_pct"] = (
        d.groupby("company_en")["mom_pct"]
         .transform(lambda s: s.rolling(window, min_periods=1).mean())
    )
    return d


# --------------------------------------------------------------------------
# Report orchestration
# --------------------------------------------------------------------------

def build_report(data_dir, out_dir, own_company=None, monthly_csv=None):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tables = load_yoy_tables(data_dir)

    benchmark = build_benchmark(tables)
    benchmark.to_csv(out_dir / "benchmark_cross_metric.csv", index=False)

    concentration = concentration_summary(tables)
    concentration.to_csv(out_dir / "market_concentration_hhi.csv", index=False)

    with pd.ExcelWriter(out_dir / "competitor_report.xlsx") as writer:
        benchmark.to_excel(writer, sheet_name="benchmark", index=False)
        concentration.to_excel(writer, sheet_name="concentration_hhi", index=False)
        for metric, df in tables.items():
            df.to_excel(writer, sheet_name=metric[:31], index=False)
            leaders = growth_leaders(df)
            laggards = growth_laggards(df)
            pd.concat([leaders.assign(group="leader"), laggards.assign(group="laggard")]) \
                .to_excel(writer, sheet_name=f"{metric[:24]}_growth", index=False)

    for metric, df in tables.items():
        label = METRICS[metric]["label"]
        plot_market_share_bar(df, label, out_dir / f"{metric}_market_share.png", own_company)
        plot_growth_vs_share(df, label, out_dir / f"{metric}_growth_vs_share.png", own_company)
        plot_share_shift(df, label, out_dir / f"{metric}_share_shift.png", own_company)

    if monthly_csv:
        df_ts = load_monthly_company_timeseries(monthly_csv)
        for metric in df_ts["metric"].unique():
            plot_share_trend(df_ts, metric, out_dir / f"{metric}_monthly_share_trend.png", own_company)
            monthly_rank_trend(df_ts, metric).to_csv(out_dir / f"{metric}_monthly_rank.csv")
            momentum(df_ts, metric).to_csv(out_dir / f"{metric}_monthly_momentum.csv", index=False)

    print(f"Report written to {out_dir}/")
    return benchmark, concentration


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", default="data/raw")
    ap.add_argument("--out", default="output")
    ap.add_argument("--own-company", default=None,
                     help='e.g. "Mahan Air" -- highlighted in every chart')
    ap.add_argument("--monthly-csv", default=None,
                     help="optional long-format monthly time series (date, company_en, metric, value)")
    args = ap.parse_args()
    build_report(args.data_dir, args.out, args.own_company, args.monthly_csv)


if __name__ == "__main__":
    main()
