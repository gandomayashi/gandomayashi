import pandas as pd

from src.config import load_settings
from src.time_analysis import add_rolling_averages, add_time_columns, time_series_metrics


def _sample_df():
    return pd.DataFrame(
        {
            "review_id": [f"r{i}" for i in range(6)],
            "airline_name": ["Air A"] * 3 + ["Air B"] * 3,
            "date_flown": pd.to_datetime(
                ["2024-01-10", "2024-02-15", "2024-03-01", "2024-01-05", "2024-01-20", "2024-02-10"]
            ),
            "sentiment_label": ["positive", "negative", "neutral", "positive", "positive", "negative"],
            "sentiment_score": [0.6, -0.5, 0.0, 0.7, 0.4, -0.6],
        }
    )


def test_add_time_columns_derives_year_month_quarter():
    settings = load_settings()
    df = add_time_columns(_sample_df(), settings)
    assert df.loc[0, "flight_year"] == 2024
    assert df.loc[0, "flight_month"] == 1
    assert df.loc[0, "flight_year_month"] == "2024-01"
    assert df.loc[0, "flight_quarter"] == "2024Q1"


def test_time_series_metrics_includes_market_row():
    settings = load_settings()
    df = add_time_columns(_sample_df(), settings)
    metrics = time_series_metrics(df, settings, "flight_year_month")
    assert "Market (All Airlines)" in metrics["airline_name"].values
    jan_air_a = metrics[(metrics["airline_name"] == "Air A") & (metrics["flight_year_month"] == "2024-01")]
    assert jan_air_a.iloc[0]["n_reviews"] == 1


def test_rolling_average_columns_added():
    settings = load_settings()
    df = add_time_columns(_sample_df(), settings)
    metrics = time_series_metrics(df, settings, "flight_year_month")
    rolled = add_rolling_averages(metrics, settings, "flight_year_month")
    assert any(col.endswith("_rolling_3m") for col in rolled.columns)
