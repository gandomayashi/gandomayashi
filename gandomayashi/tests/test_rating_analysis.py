import numpy as np
import pandas as pd

from src.config import load_settings
from src.rating_analysis import add_service_average_score, rank_airlines_by_service, rating_statistics


def _sample_df():
    return pd.DataFrame(
        {
            "review_id": ["r1", "r2", "r3", "r4"],
            "airline_name": ["Air A", "Air A", "Air B", "Air B"],
            "seat_comfort": [5, 4, 2, np.nan],
            "cabin_staff_service": [5, np.nan, 1, 2],
        }
    )


def test_add_service_average_score():
    df = add_service_average_score(_sample_df(), ["seat_comfort", "cabin_staff_service"])
    assert df.loc[0, "service_average_score"] == 5.0
    assert df.loc[1, "service_average_score"] == 4.0
    assert df.loc[3, "available_rating_count"] == 1


def test_rating_statistics_computes_coverage_and_mean():
    settings = load_settings()
    df = _sample_df()
    stats = rating_statistics(df, settings, "airline_name")
    seat_air_a = stats[(stats["group"] == "Air A") & (stats["rating_column"] == "seat_comfort")].iloc[0]
    assert seat_air_a["n_valid"] == 2
    assert seat_air_a["mean"] == 4.5


def test_rank_airlines_by_service_excludes_low_sample(monkeypatch):
    settings = load_settings()
    df = add_service_average_score(_sample_df(), settings.rating_columns)
    ranking = rank_airlines_by_service(df, settings)
    # min_reviews_per_airline defaults to 10, well above our 2-row-per-airline sample
    assert not ranking["eligible_for_ranking"].any()
    assert ranking["mean_service_average"].isna().all()
