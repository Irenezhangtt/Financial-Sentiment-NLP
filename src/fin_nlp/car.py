
import numpy as np
import pandas as pd


def aggregate_firm_day(news: pd.DataFrame) -> pd.DataFrame:
    required = {"ticker", "date", "sentiment"}
    if missing := required - set(news.columns):
        raise ValueError(f"Missing columns: {sorted(missing)}")
    out = news.copy()
    out["date"] = pd.to_datetime(out["date"])
    return out.groupby(["ticker", "date"], as_index=False).agg(sentiment=("sentiment", "mean"), article_count=("sentiment", "size"))


def market_model_abnormal_returns(returns: pd.DataFrame, estimation_window: tuple[int, int] = (-120, -21), min_observations: int = 60) -> pd.Series:
    """Fit stock_return = alpha + beta*market_return on relative days in estimation window."""
    required = {"relative_day", "stock_return", "market_return"}
    if missing := required - set(returns.columns):
        raise ValueError(f"Missing columns: {sorted(missing)}")
    lo, hi = estimation_window
    estimation = returns[returns["relative_day"].between(lo, hi)].dropna(subset=["stock_return", "market_return"])
    if len(estimation) < min_observations:
        raise ValueError(f"Need at least {min_observations} estimation observations; got {len(estimation)}")
    x = np.column_stack([np.ones(len(estimation)), estimation["market_return"].to_numpy()])
    alpha, beta = np.linalg.lstsq(x, estimation["stock_return"].to_numpy(), rcond=None)[0]
    expected = alpha + beta * returns["market_return"]
    return returns["stock_return"] - expected


def calculate_car(returns: pd.DataFrame, event_window: tuple[int, int] = (-5, 5), estimation_window: tuple[int, int] = (-120, -21), min_observations: int = 60) -> pd.DataFrame:
    frame = returns.sort_values("relative_day").copy()
    frame["abnormal_return"] = market_model_abnormal_returns(frame, estimation_window, min_observations)
    lo, hi = event_window
    event = frame[frame["relative_day"].between(lo, hi)].copy()
    event["car"] = event["abnormal_return"].cumsum()
    return event


def analyze_events(returns: pd.DataFrame, event_window=(-5, 5), estimation_window=(-120, -21), min_observations=60) -> pd.DataFrame:
    required = {"event_id", "relative_day", "stock_return", "market_return"}
    if missing := required - set(returns.columns):
        raise ValueError(f"Missing columns: {sorted(missing)}")
    rows = []
    for event_id, group in returns.groupby("event_id"):
        event = calculate_car(group, event_window, estimation_window, min_observations)
        rows.append({"event_id": event_id, "car": event["abnormal_return"].sum(), "event_days": len(event)})
    return pd.DataFrame(rows)

