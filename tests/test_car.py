import numpy as np
import pandas as pd

from fin_nlp.car import aggregate_firm_day, calculate_car


def test_firm_day_aggregation():
    data = pd.DataFrame({"ticker": ["A", "A"], "date": ["2024-01-01"] * 2, "sentiment": [1, -1]})
    result = aggregate_firm_day(data)
    assert result.loc[0, "sentiment"] == 0
    assert result.loc[0, "article_count"] == 2


def test_car_recovers_event_shock():
    days = np.arange(-130, 11)
    market = np.linspace(-0.01, 0.01, len(days))
    stock = 0.001 + 1.2 * market
    stock[days == 0] += 0.05
    frame = pd.DataFrame({"relative_day": days, "market_return": market, "stock_return": stock})
    event = calculate_car(frame)
    assert abs(event["car"].iloc[-1] - 0.05) < 1e-10

