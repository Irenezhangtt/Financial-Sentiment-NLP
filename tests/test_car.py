import numpy as np
import pandas as pd
import pytest

from fin_nlp.car import aggregate_firm_day, calculate_car
from fin_nlp.car_study import (
    aggregate_news_events,
    build_event_return_panel,
    clustered_sentiment_regressions,
    estimate_event_cars,
    summarize_car,
    winsorize_car_events,
)


def test_firm_day_aggregation():
    data = pd.DataFrame(
        {"ticker": ["A", "A"], "date": ["2024-01-01"] * 2, "sentiment": [1, -1]}
    )
    result = aggregate_firm_day(data)
    assert result.loc[0, "sentiment"] == 0
    assert result.loc[0, "article_count"] == 2


def test_car_recovers_event_shock():
    days = np.arange(-130, 11)
    market = np.linspace(-0.01, 0.01, len(days))
    stock = 0.001 + 1.2 * market
    stock[days == 0] += 0.05
    frame = pd.DataFrame(
        {"relative_day": days, "market_return": market, "stock_return": stock}
    )
    event = calculate_car(frame)
    assert abs(event["car"].iloc[-1] - 0.05) < 1e-10


def test_news_event_aggregation_assigns_sentiment_groups():
    news = pd.DataFrame(
        {
            "ticker": ["A", "A", "B"],
            "published_at": ["2024-01-02", "2024-01-02", "2024-01-03"],
            "title": ["one", "two", "three"],
            "sentiment": [1.0, 0.0, -1.0],
        }
    )
    events = aggregate_news_events(news)
    assert events.loc[events["ticker"] == "A", "sentiment_group"].item() == "positive"
    assert events.loc[events["ticker"] == "A", "article_count"].item() == 2
    assert events.loc[events["ticker"] == "B", "sentiment_group"].item() == "negative"


def test_full_event_panel_and_study_statistics():
    dates = pd.bdate_range("2023-01-02", periods=180)
    market = np.linspace(100, 115, len(dates))
    stock_a = market * 1.1
    stock_b = market * 0.9
    event_date = dates[140]
    stock_a[141:] *= 1.03
    stock_b[141:] *= 0.98
    prices = pd.DataFrame({"SPY": market, "A": stock_a, "B": stock_b}, index=dates)
    events = pd.DataFrame(
        {
            "event_id": ["A_event", "B_event"],
            "ticker": ["A", "B"],
            "news_date": [event_date, event_date],
            "sentiment": [1.0, -1.0],
            "sentiment_group": ["positive", "negative"],
            "article_count": [1, 1],
            "headline": ["good", "bad"],
        }
    )
    metadata, panel = build_event_return_panel(events, prices)
    results, abnormal = estimate_event_cars(metadata, panel)
    assert len(results) == 2
    assert results.loc[results["ticker"] == "A", "car_0_0"].item() > 0.02
    assert results.loc[results["ticker"] == "B", "car_0_0"].item() < -0.01
    assert len(abnormal) == 282
    assert set(summarize_car(results)["sentiment_group"]) == {"negative", "positive"}


def test_clustered_sentiment_regression_has_positive_slope():
    events = pd.DataFrame(
        {
            "ticker": ["A", "A", "B", "B", "C", "C"],
            "sentiment": [-1, 1, -1, 1, -1, 1],
            "car_0_1": [-0.03, 0.02, -0.01, 0.04, -0.02, 0.03],
        }
    )
    result = clustered_sentiment_regressions(events)
    assert result.loc[0, "sentiment_beta"] > 0
    assert result.loc[0, "n_tickers"] == 3


def test_winsorize_car_events_clips_outliers_without_changing_inputs():
    events = pd.DataFrame({"car_0_1": [-100.0, 0.0, 1.0, 2.0, 100.0]})
    clipped = winsorize_car_events(events, 0.2, 0.8)
    assert clipped["car_0_1"].min() == pytest.approx(-20.0)
    assert clipped["car_0_1"].max() == pytest.approx(21.6)
    assert events["car_0_1"].min() == -100.0
