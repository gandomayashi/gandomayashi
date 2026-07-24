"""Interactive Streamlit dashboard for the multi-airline competitor analysis.

Reads the already-computed outputs (data/processed/*.parquet and
outputs/airline_competitor_analysis.xlsx) produced by ``python main.py``
rather than re-running the NLP/ML pipeline live -- that pipeline takes
minutes, which would make every filter interaction painfully slow.

اجرا:
    streamlit run dashboard/app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import get_output_folder  # noqa: E402

st.set_page_config(page_title="Airline Competitor Analysis", layout="wide")

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
OUTPUT_DIR = get_output_folder()
EXCEL_REPORT_PATH = OUTPUT_DIR / "airline_competitor_analysis.xlsx"


@st.cache_data
def load_cleaned_reviews() -> pd.DataFrame:
    path = PROCESSED_DIR / "cleaned_reviews.parquet"
    return pd.read_parquet(path) if path.exists() else pd.DataFrame()


@st.cache_data
def load_aspect_reviews() -> pd.DataFrame:
    path = PROCESSED_DIR / "aspect_level_reviews.parquet"
    return pd.read_parquet(path) if path.exists() else pd.DataFrame()


@st.cache_data
def load_excel_sheet(sheet_name: str) -> pd.DataFrame:
    if not EXCEL_REPORT_PATH.exists():
        return pd.DataFrame()
    try:
        return pd.read_excel(EXCEL_REPORT_PATH, sheet_name=sheet_name)
    except ValueError:
        return pd.DataFrame()


def apply_sidebar_filters(df: pd.DataFrame) -> pd.DataFrame:
    st.sidebar.header("فیلترها")

    if "airline_name" in df.columns:
        airlines = sorted(df["airline_name"].dropna().unique())
        selected_airlines = st.sidebar.multiselect("ایرلاین", airlines, default=airlines)
        df = df[df["airline_name"].isin(selected_airlines)]

    if "type_of_traveller" in df.columns:
        traveller_types = sorted(df["type_of_traveller"].dropna().unique())
        selected_types = st.sidebar.multiselect("نوع مسافر", traveller_types, default=traveller_types)
        df = df[df["type_of_traveller"].isin(selected_types) | df["type_of_traveller"].isna()]

    if "seat_type" in df.columns:
        seat_types = sorted(df["seat_type"].dropna().unique())
        selected_seats = st.sidebar.multiselect("نوع صندلی", seat_types, default=seat_types)
        df = df[df["seat_type"].isin(selected_seats) | df["seat_type"].isna()]

    if "sentiment_label" in df.columns:
        labels = sorted(df["sentiment_label"].dropna().unique())
        selected_labels = st.sidebar.multiselect("احساس", labels, default=labels)
        df = df[df["sentiment_label"].isin(selected_labels)]

    if "detected_language" in df.columns:
        show_non_english = st.sidebar.checkbox("شامل نظرات غیرانگلیسی هم بشود", value=True)
        if not show_non_english:
            df = df[df["detected_language"] == "en"]

    return df


def page_executive_overview(reviews_df: pd.DataFrame) -> None:
    st.header("خلاصه‌ی مدیریتی")

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("تعداد کل نظرات", f"{len(reviews_df):,}")
    col2.metric("تعداد ایرلاین‌ها", reviews_df["airline_name"].nunique() if "airline_name" in reviews_df.columns else "-")
    if "sentiment_label" in reviews_df.columns and len(reviews_df):
        pct_positive = (reviews_df["sentiment_label"] == "positive").mean() * 100
        col3.metric("درصد نظرات مثبت", f"{pct_positive:.1f}%")
    if "composite_score_weighted" in reviews_df.columns:
        col4.metric("میانگین امتیاز ترکیبی", f"{reviews_df['composite_score_weighted'].mean():.2f}")

    ranking_df = load_excel_sheet("Airline_Ranking")
    if not ranking_df.empty and {"bayesian_score", "airline_name"}.issubset(ranking_df.columns):
        st.subheader("رتبه‌بندی ایرلاین‌ها (Bayesian Score)")
        fig = px.bar(ranking_df.sort_values("bayesian_score"), x="bayesian_score", y="airline_name", orientation="h")
        st.plotly_chart(fig, use_container_width=True)

    if "sentiment_label" in reviews_df.columns and not reviews_df.empty:
        st.subheader("توزیع احساسات")
        counts = reviews_df["sentiment_label"].value_counts().reset_index()
        counts.columns = ["sentiment_label", "count"]
        fig = px.pie(counts, names="sentiment_label", values="count")
        st.plotly_chart(fig, use_container_width=True)


def page_airline_ranking() -> None:
    st.header("رتبه‌بندی ایرلاین‌ها")
    ranking_df = load_excel_sheet("Airline_Ranking")
    if ranking_df.empty:
        st.info("داده‌ای برای رتبه‌بندی موجود نیست.")
        return
    st.dataframe(ranking_df, use_container_width=True)
    st.download_button("دانلود CSV", ranking_df.to_csv(index=False).encode("utf-8-sig"), "airline_ranking.csv")

    per_metric_df = load_excel_sheet("Market_Benchmark")
    if not per_metric_df.empty:
        st.subheader("رتبه به تفکیک هر شاخص")
        st.dataframe(per_metric_df, use_container_width=True)


def page_rating_analysis(reviews_df: pd.DataFrame) -> None:
    st.header("تحلیل امتیازات")
    rating_summary = load_excel_sheet("Rating_Summary")
    if not rating_summary.empty:
        st.dataframe(rating_summary, use_container_width=True)

    if "composite_score_weighted" in reviews_df.columns and "airline_name" in reviews_df.columns:
        st.subheader("توزیع امتیاز ترکیبی به تفکیک ایرلاین")
        fig = px.box(reviews_df, x="airline_name", y="composite_score_weighted")
        st.plotly_chart(fig, use_container_width=True)


def page_aspect_analysis(aspects_df: pd.DataFrame) -> None:
    st.header("تحلیل مبتنی بر جنبه (Aspect-Based)")
    if aspects_df.empty:
        st.info("داده‌ای برای تحلیل جنبه‌ای موجود نیست.")
        return

    if "airline_name" in aspects_df.columns:
        airlines = sorted(aspects_df["airline_name"].dropna().unique())
        selected = st.multiselect("ایرلاین", airlines, default=airlines, key="aspect_airline_filter")
        aspects_df = aspects_df[aspects_df["airline_name"].isin(selected)]

    summary = aspects_df.groupby(["airline_name", "aspect"]).agg(
        net_score=("aspect_sentiment_score", "mean"),
        mention_count=("aspect", "size"),
    ).reset_index()

    st.subheader("Heatmap امتیاز خالص هر جنبه")
    pivot = summary.pivot(index="aspect", columns="airline_name", values="net_score")
    fig = px.imshow(pivot, color_continuous_scale="RdYlGn", zmin=-1, zmax=1, aspect="auto")
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("جدول کامل")
    st.dataframe(summary.sort_values("mention_count", ascending=False), use_container_width=True)


def page_strengths_weaknesses() -> None:
    st.header("نقاط قوت و ضعف")
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("نقاط قوت")
        st.dataframe(load_excel_sheet("Strengths"), use_container_width=True)
    with col2:
        st.subheader("نقاط ضعف")
        st.dataframe(load_excel_sheet("Weaknesses"), use_container_width=True)


def page_time_trends() -> None:
    st.header("روند زمانی")
    monthly = load_excel_sheet("Monthly_Trends")
    if monthly.empty or not {"period", "avg_rating"}.issubset(monthly.columns):
        st.info("داده‌ای برای روند زمانی موجود نیست.")
        return

    if "airline_name" in monthly.columns:
        airlines = sorted(monthly["airline_name"].dropna().unique())
        selected = st.multiselect("ایرلاین", airlines, default=airlines, key="trend_airline_filter")
        monthly = monthly[monthly["airline_name"].isin(selected)]
        fig = px.line(monthly, x="period", y="avg_rating", color="airline_name", markers=True)
    else:
        fig = px.line(monthly, x="period", y="avg_rating", markers=True)
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("موضوعات نوظهور/در حال کاهش")
    st.dataframe(load_excel_sheet("Emerging_Issues"), use_container_width=True)


def page_competitive_benchmarking() -> None:
    st.header("محک‌زنی رقابتی")
    st.subheader("شکاف رقابتی")
    st.dataframe(load_excel_sheet("Competitive_Gaps"), use_container_width=True)

    st.subheader("ثبات کیفیت خدمات")
    st.dataframe(load_excel_sheet("Service_Consistency"), use_container_width=True)

    st.subheader("SWOT")
    swot_df = load_excel_sheet("SWOT")
    if not swot_df.empty and "airline_name" in swot_df.columns:
        airline = st.selectbox("ایرلاین", sorted(swot_df["airline_name"].unique()))
        filtered = swot_df[swot_df["airline_name"] == airline]
        for category in ("strengths", "weaknesses", "opportunities", "threats"):
            rows = filtered[filtered["category"] == category]
            if not rows.empty:
                st.markdown(f"**{category}**")
                for statement in rows["statement"]:
                    st.markdown(f"- {statement}")


def page_iranian_opportunities() -> None:
    st.header("فرصت‌های ایرلاین ایرانی")
    st.dataframe(load_excel_sheet("Iranian_Airline_Opportunities"), use_container_width=True)


def page_data_quality() -> None:
    st.header("کیفیت داده‌ها")
    st.dataframe(load_excel_sheet("Data_Quality"), use_container_width=True)


def main() -> None:
    st.title("داشبورد تحلیل رقبا - ایرلاین‌های بین‌المللی")

    reviews_df = load_cleaned_reviews()
    aspects_df = load_aspect_reviews()

    if reviews_df.empty:
        st.warning("هیچ داده‌ی پردازش‌شده‌ای پیدا نشد. ابتدا `python main.py --step all` را اجرا کنید.")
        return

    filtered_reviews_df = apply_sidebar_filters(reviews_df)

    page = st.sidebar.radio(
        "صفحه",
        [
            "Executive Overview", "Airline Ranking", "Rating Analysis", "Aspect-Based Analysis",
            "Strengths and Weaknesses", "Time Trends", "Competitive Benchmarking",
            "Iranian Airline Opportunities", "Data Quality",
        ],
    )

    if page == "Executive Overview":
        page_executive_overview(filtered_reviews_df)
    elif page == "Airline Ranking":
        page_airline_ranking()
    elif page == "Rating Analysis":
        page_rating_analysis(filtered_reviews_df)
    elif page == "Aspect-Based Analysis":
        page_aspect_analysis(aspects_df)
    elif page == "Strengths and Weaknesses":
        page_strengths_weaknesses()
    elif page == "Time Trends":
        page_time_trends()
    elif page == "Competitive Benchmarking":
        page_competitive_benchmarking()
    elif page == "Iranian Airline Opportunities":
        page_iranian_opportunities()
    elif page == "Data Quality":
        page_data_quality()

    st.sidebar.download_button(
        "دانلود داده‌ی فیلترشده (CSV)",
        filtered_reviews_df.to_csv(index=False).encode("utf-8-sig"),
        "filtered_reviews.csv",
    )


if __name__ == "__main__":
    main()
