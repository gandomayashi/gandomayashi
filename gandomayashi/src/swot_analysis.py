"""Data-driven SWOT generation and competitor-opportunity analysis.

Every generated statement references an actual computed number pulled from
the outputs of earlier stages (aspect summary, competitive gaps, trend
tests, service consistency) -- never generic, number-free boilerplate.
"""

from __future__ import annotations

import pandas as pd

from src.config import setup_logging

logger = setup_logging()


def _weak_aspect_names(airline_aspects: pd.DataFrame, weakness_threshold: float) -> set[str]:
    if airline_aspects.empty:
        return set()
    return set(airline_aspects[airline_aspects["net_score"] <= weakness_threshold]["aspect"])


def build_airline_swot(airline_name: str, aspect_summary_df: pd.DataFrame, gaps_df: pd.DataFrame,
                        trend_tests_df: pd.DataFrame, consistency_df: pd.DataFrame,
                        strength_threshold: float = 0.15, weakness_threshold: float = -0.15) -> dict:
    """SWOT داده‌محور یک ایرلاین را از خروجی‌های محاسبه‌شده‌ی مراحل قبلی می‌سازد.

    ورودی‌ها خروجی مستقیم توابع دیگر پروژه‌اند:
    - aspect_summary_df: ستون‌های airline_name, aspect, net_score, mention_count
    - gaps_df: خروجی competitor_analysis.compute_competitive_gaps
    - trend_tests_df: خروجی time_series_analysis.build_trend_tests_by_group
    - consistency_df: خروجی competitor_analysis.compute_service_consistency_score
    """
    strengths: list[str] = []
    weaknesses: list[str] = []
    opportunities: list[str] = []
    threats: list[str] = []

    airline_aspects = aspect_summary_df[aspect_summary_df["airline_name"] == airline_name] if not aspect_summary_df.empty else pd.DataFrame()
    for _, row in airline_aspects.iterrows():
        if row["net_score"] >= strength_threshold:
            strengths.append(
                f"{row['aspect']}: امتیاز خالص احساس {row['net_score']:.2f} در {int(row['mention_count'])} اشاره (نقطه قوت با شواهد کافی)"
            )
        elif row["net_score"] <= weakness_threshold:
            weaknesses.append(
                f"{row['aspect']}: امتیاز خالص احساس {row['net_score']:.2f} در {int(row['mention_count'])} اشاره (نقطه ضعف با شواهد کافی)"
            )

    if not gaps_df.empty and "airline_name" in gaps_df.columns:
        airline_gap = gaps_df[gaps_df["airline_name"] == airline_name]
        if not airline_gap.empty:
            gap_value = airline_gap.iloc[0]["gap_from_market"]
            if gap_value > 0:
                strengths.append(f"عملکرد کلی {gap_value:.2f} واحد بالاتر از میانگین بازار")
            else:
                weaknesses.append(f"عملکرد کلی {abs(gap_value):.2f} واحد پایین‌تر از میانگین بازار")

    if not trend_tests_df.empty and "airline_name" in trend_tests_df.columns:
        airline_trend = trend_tests_df[trend_tests_df["airline_name"] == airline_name]
        if not airline_trend.empty:
            direction = airline_trend.iloc[0]["trend_direction"]
            slope = airline_trend.iloc[0]["trend_slope"]
            if "Improvement" in direction:
                strengths.append(f"روند امتیازات: {direction} (شیب={slope})")
            elif "Decline" in direction:
                threats.append(f"روند امتیازات رو به کاهش است: {direction} (شیب={slope})")

    if not consistency_df.empty and "airline_name" in consistency_df.columns:
        airline_consistency = consistency_df[consistency_df["airline_name"] == airline_name]
        if not airline_consistency.empty:
            score = airline_consistency.iloc[0]["service_consistency_score"]
            if score >= 60:
                strengths.append(f"ثبات کیفیت خدمات بالا (امتیاز {score:.0f} از ۱۰۰)")
            elif score <= 30:
                weaknesses.append(f"ثبات کیفیت خدمات پایین (امتیاز {score:.0f} از ۱۰۰)؛ تجربه‌ی مسافران غیرقابل‌پیش‌بینی است")

    # فرصت‌ها: ضعف‌های مشترک رقبا که برای این ایرلاین نقطه‌قوت یا خنثی است
    if not aspect_summary_df.empty:
        own_weak = _weak_aspect_names(airline_aspects, weakness_threshold)
        competitor_weak = aspect_summary_df[
            (aspect_summary_df["airline_name"] != airline_name) & (aspect_summary_df["net_score"] <= weakness_threshold)
        ]
        for aspect, group in competitor_weak.groupby("aspect"):
            if aspect in own_weak:
                continue
            n_competitors_weak = group["airline_name"].nunique()
            opportunities.append(f"{aspect}: {n_competitors_weak} رقیب در این جنبه ضعیف عمل می‌کنند؛ فرصت تمایز رقابتی")

    return {
        "airline": airline_name,
        "strengths": strengths,
        "weaknesses": weaknesses,
        "opportunities": opportunities,
        "threats": threats,
    }


def build_iranian_airline_opportunities(iranian_airline: str, aspect_summary_df: pd.DataFrame,
                                         weakness_threshold: float = -0.15) -> pd.DataFrame:
    """گزارش فرصت‌های بهبود/تمایز برای یک ایرلاین ایرانی: مهم‌ترین ضعف‌های
    مشترک رقبای خارجی که ایرلاین ایرانی می‌تواند در آن‌ها متمایز شود."""
    if aspect_summary_df.empty:
        return pd.DataFrame()

    competitors = aspect_summary_df[aspect_summary_df["airline_name"] != iranian_airline]
    own = aspect_summary_df[aspect_summary_df["airline_name"] == iranian_airline].set_index("aspect")

    rows = []
    for aspect, group in competitors.groupby("aspect"):
        competitor_avg_net_score = group["net_score"].mean()
        if competitor_avg_net_score > weakness_threshold:
            continue

        n_weak_competitors = int((group["net_score"] <= weakness_threshold).sum())
        own_net_score = float(own.loc[aspect, "net_score"]) if aspect in own.index else None

        rows.append({
            "aspect": aspect,
            "competitor_avg_net_score": round(float(competitor_avg_net_score), 3),
            "n_weak_competitors": n_weak_competitors,
            "own_net_score": round(own_net_score, 3) if own_net_score is not None else None,
            "opportunity_type": (
                "تمایز فوری (ما همین حالا در این جنبه خوب عمل می‌کنیم)"
                if own_net_score is not None and own_net_score > 0
                else "فرصت بهبود برای تمایز رقابتی"
            ),
        })

    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values("competitor_avg_net_score").reset_index(drop=True)


if __name__ == "__main__":
    aspect_summary = pd.DataFrame({
        "airline_name": ["Iran Air", "Iran Air", "Emirates", "Emirates", "Qatar Airways", "Qatar Airways"],
        "aspect": ["seat_comfort", "wifi_and_connectivity"] * 3,
        "net_score": [0.3, -0.4, 0.5, -0.3, 0.4, -0.35],
        "mention_count": [50, 20, 80, 30, 70, 25],
    })
    gaps = pd.DataFrame({"airline_name": ["Iran Air", "Emirates", "Qatar Airways"], "gap_from_market": [-0.2, 0.3, 0.1]})
    trends = pd.DataFrame({"airline_name": ["Iran Air"], "trend_direction": ["Decline"], "trend_slope": [-0.02]})
    consistency = pd.DataFrame({"airline_name": ["Iran Air"], "service_consistency_score": [25.0]})

    swot = build_airline_swot("Iran Air", aspect_summary, gaps, trends, consistency)
    for key, items in swot.items():
        if isinstance(items, list):
            print(f"\n{key}:")
            for item in items:
                print(f"  - {item}")

    opportunities = build_iranian_airline_opportunities("Iran Air", aspect_summary)
    print("\nOpportunities:")
    print(opportunities.to_string(index=False))
