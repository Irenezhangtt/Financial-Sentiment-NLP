from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from .car import market_model_abnormal_returns
from .models import create_model

SENTIMENT_VALUE = {"negative": -1.0, "neutral": 0.0, "positive": 1.0}


def load_news_dataset(dataset_name: str, split: str = "train") -> pd.DataFrame:
    """Load ticker-linked financial news from Hugging Face."""
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise RuntimeError(
            "Install the data dependencies: pip install -e '.[data]'"
        ) from exc
    raw = load_dataset(dataset_name, split=split).to_pandas()
    required = {"symbol", "Title", "Publishdate"}
    if missing := required - set(raw.columns):
        raise ValueError(f"News dataset is missing columns: {sorted(missing)}")
    frame = raw.rename(
        columns={"symbol": "ticker", "Title": "title", "Publishdate": "published_at"}
    )
    frame["ticker"] = frame["ticker"].astype(str).str.strip().str.upper()
    frame["published_at"] = pd.to_datetime(frame["published_at"], errors="coerce")
    frame["title"] = frame["title"].fillna("").astype(str).str.strip()
    frame = frame.dropna(subset=["published_at"])
    frame = frame[(frame["ticker"] != "") & (frame["title"] != "")]
    return frame.drop_duplicates(["ticker", "published_at", "title"]).reset_index(
        drop=True
    )


def classify_news(
    news: pd.DataFrame,
    model_name: str = "finbert",
    model_config: dict | None = None,
) -> pd.DataFrame:
    """Classify headlines and attach numeric sentiment in {-1, 0, 1}."""
    if "title" not in news:
        raise ValueError("News data must contain a title column")
    model = create_model(model_name, model_config)
    out = news.copy()
    out["sentiment_label"] = model.predict(out["title"].tolist())
    invalid = set(out["sentiment_label"]) - set(SENTIMENT_VALUE)
    if invalid:
        raise ValueError(f"Model returned invalid sentiment labels: {sorted(invalid)}")
    out["sentiment"] = out["sentiment_label"].map(SENTIMENT_VALUE)
    return out


def aggregate_news_events(news: pd.DataFrame, threshold: float = 0.2) -> pd.DataFrame:
    """Aggregate article sentiment to ticker-publication-day events."""
    required = {"ticker", "published_at", "sentiment"}
    if missing := required - set(news.columns):
        raise ValueError(f"News data is missing columns: {sorted(missing)}")
    frame = news.copy()
    frame["news_date"] = pd.to_datetime(frame["published_at"]).dt.normalize()
    events = frame.groupby(["ticker", "news_date"], as_index=False).agg(
        sentiment=("sentiment", "mean"),
        article_count=("sentiment", "size"),
        headline=("title", "first"),
    )
    events["sentiment_group"] = np.select(
        [events["sentiment"] < -threshold, events["sentiment"] > threshold],
        ["negative", "positive"],
        default="neutral",
    )
    events["event_id"] = (
        events["ticker"] + "_" + events["news_date"].dt.strftime("%Y%m%d")
    )
    return events


def download_adjusted_closes(
    tickers: list[str],
    start: str | pd.Timestamp,
    end: str | pd.Timestamp,
    market_ticker: str = "SPY",
    chunk_size: int = 75,
) -> pd.DataFrame:
    """Download auto-adjusted closes from Yahoo Finance in resilient chunks."""
    try:
        import yfinance as yf
    except ImportError as exc:
        raise RuntimeError(
            "Install the data dependencies: pip install -e '.[data]'"
        ) from exc
    symbols = sorted(set(tickers) | {market_ticker})
    pieces = []
    for offset in range(0, len(symbols), chunk_size):
        chunk = symbols[offset : offset + chunk_size]
        raw = yf.download(
            chunk,
            start=pd.Timestamp(start).strftime("%Y-%m-%d"),
            end=pd.Timestamp(end).strftime("%Y-%m-%d"),
            auto_adjust=True,
            progress=False,
            threads=True,
            group_by="column",
        )
        if raw.empty:
            continue
        close = (
            raw["Close"] if isinstance(raw.columns, pd.MultiIndex) else raw[["Close"]]
        )
        if isinstance(close, pd.Series):
            close = close.to_frame(name=chunk[0])
        elif len(chunk) == 1 and list(close.columns) == ["Close"]:
            close.columns = chunk
        pieces.append(close)
    if not pieces:
        raise RuntimeError("No market prices were downloaded")
    prices = pd.concat(pieces, axis=1)
    prices = prices.loc[:, ~prices.columns.duplicated()].sort_index()
    prices.index = pd.to_datetime(prices.index).tz_localize(None)
    return prices.dropna(axis=1, how="all")


def build_event_return_panel(
    events: pd.DataFrame,
    prices: pd.DataFrame,
    market_ticker: str = "SPY",
    relative_range: tuple[int, int] = (-130, 10),
    align_next_trading_day: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Align news to trading days and create event-time stock/market returns."""
    if market_ticker not in prices:
        raise ValueError(f"Market ticker {market_ticker!r} is absent from prices")
    returns = prices.pct_change(fill_method=None)
    market = returns[market_ticker].dropna()
    calendar = market.index
    lo, hi = relative_range
    daily_rows = []
    event_rows = []
    for row in events.itertuples(index=False):
        if row.ticker not in returns:
            continue
        news_date = pd.Timestamp(row.news_date).normalize()
        side = "right" if align_next_trading_day else "left"
        event_position = int(calendar.searchsorted(news_date, side=side))
        if event_position >= len(calendar):
            continue
        start_position = event_position + lo
        end_position = event_position + hi
        if start_position < 0 or end_position >= len(calendar):
            continue
        dates = calendar[start_position : end_position + 1]
        stock = returns[row.ticker].reindex(dates)
        market_values = market.reindex(dates)
        panel = pd.DataFrame(
            {
                "event_id": row.event_id,
                "ticker": row.ticker,
                "news_date": news_date,
                "event_date": calendar[event_position],
                "relative_day": np.arange(lo, hi + 1),
                "stock_return": stock.to_numpy(),
                "market_return": market_values.to_numpy(),
                "sentiment": row.sentiment,
                "sentiment_group": row.sentiment_group,
                "article_count": row.article_count,
            }
        )
        if panel[["stock_return", "market_return"]].notna().sum().min() < 100:
            continue
        daily_rows.append(panel)
        event_rows.append(
            {
                "event_id": row.event_id,
                "ticker": row.ticker,
                "news_date": news_date,
                "event_date": calendar[event_position],
                "sentiment": row.sentiment,
                "sentiment_group": row.sentiment_group,
                "article_count": row.article_count,
                "headline": row.headline,
            }
        )
    if not daily_rows:
        raise RuntimeError("No events had sufficient return history")
    return pd.DataFrame(event_rows), pd.concat(daily_rows, ignore_index=True)


def estimate_event_cars(
    event_metadata: pd.DataFrame,
    daily_panel: pd.DataFrame,
    estimation_window: tuple[int, int] = (-120, -21),
    event_windows: tuple[tuple[int, int], ...] = ((0, 0), (0, 1), (0, 5)),
    min_observations: int = 60,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Estimate market-model abnormal returns and CAR for each event."""
    cars = []
    abnormal_parts = []
    for event_id, group in daily_panel.groupby("event_id", sort=False):
        try:
            abnormal = market_model_abnormal_returns(
                group, estimation_window, min_observations
            )
        except ValueError:
            continue
        enriched = group.copy()
        enriched["abnormal_return"] = abnormal
        abnormal_parts.append(enriched)
        result = {"event_id": event_id}
        for lo, hi in event_windows:
            mask = enriched["relative_day"].between(lo, hi)
            result[f"car_{lo}_{hi}"] = enriched.loc[mask, "abnormal_return"].sum(
                min_count=1
            )
        cars.append(result)
    car_frame = pd.DataFrame(cars)
    merged = event_metadata.merge(car_frame, on="event_id", how="inner")
    return merged, pd.concat(abnormal_parts, ignore_index=True)


def summarize_car(events: pd.DataFrame) -> pd.DataFrame:
    """Report group means and one-sample t-tests for every CAR window."""
    rows = []
    car_columns = [column for column in events if column.startswith("car_")]
    for column in car_columns:
        for group_name, group in events.groupby("sentiment_group"):
            values = group[column].dropna().to_numpy()
            test = stats.ttest_1samp(values, 0.0) if len(values) > 1 else None
            rows.append(
                {
                    "window": column.removeprefix("car_"),
                    "sentiment_group": group_name,
                    "n_events": len(values),
                    "mean_car": np.mean(values) if len(values) else np.nan,
                    "median_car": np.median(values) if len(values) else np.nan,
                    "standard_error": stats.sem(values) if len(values) > 1 else np.nan,
                    "t_statistic": test.statistic if test else np.nan,
                    "p_value": test.pvalue if test else np.nan,
                }
            )
    return pd.DataFrame(rows)


def clustered_sentiment_regressions(events: pd.DataFrame) -> pd.DataFrame:
    """Estimate CAR = intercept + beta*sentiment with ticker-clustered SEs."""
    rows = []
    for column in (value for value in events if value.startswith("car_")):
        sample = events[[column, "sentiment", "ticker"]].dropna()
        y = sample[column].to_numpy(dtype=float)
        x = np.column_stack(
            [np.ones(len(sample)), sample["sentiment"].to_numpy(dtype=float)]
        )
        beta = np.linalg.lstsq(x, y, rcond=None)[0]
        residual = y - x @ beta
        bread = np.linalg.pinv(x.T @ x)
        meat = np.zeros((2, 2))
        for indices in sample.groupby("ticker").groups.values():
            positions = sample.index.get_indexer(indices)
            score = x[positions].T @ residual[positions]
            meat += np.outer(score, score)
        groups = sample["ticker"].nunique()
        observations, parameters = x.shape
        correction = (
            groups / (groups - 1) * (observations - 1) / (observations - parameters)
        )
        covariance = correction * bread @ meat @ bread
        standard_error = float(np.sqrt(max(covariance[1, 1], 0.0)))
        t_statistic = float(beta[1] / standard_error) if standard_error else np.nan
        p_value = 2 * stats.t.sf(abs(t_statistic), df=groups - 1)
        total_sum = np.sum((y - y.mean()) ** 2)
        r_squared = 1 - np.sum(residual**2) / total_sum if total_sum else np.nan
        rows.append(
            {
                "window": column.removeprefix("car_"),
                "sentiment_beta": beta[1],
                "clustered_se": standard_error,
                "t_statistic": t_statistic,
                "p_value": p_value,
                "r_squared": r_squared,
                "n_events": observations,
                "n_tickers": groups,
            }
        )
    return pd.DataFrame(rows)


def cumulative_average_abnormal_returns(abnormal: pd.DataFrame) -> pd.DataFrame:
    """Calculate equal-weighted AAR and CAAR paths by sentiment group."""
    window = abnormal[abnormal["relative_day"].between(-5, 5)].copy()
    out = window.groupby(["sentiment_group", "relative_day"], as_index=False).agg(
        average_abnormal_return=("abnormal_return", "mean"),
        n_events=("abnormal_return", "count"),
    )
    out["caar"] = out.groupby("sentiment_group")["average_abnormal_return"].cumsum()
    return out


def winsorize_car_events(
    events: pd.DataFrame, lower_quantile: float = 0.01, upper_quantile: float = 0.99
) -> pd.DataFrame:
    """Clip each CAR outcome to reduce sensitivity to extreme event returns."""
    if not 0 <= lower_quantile < upper_quantile <= 1:
        raise ValueError("Winsorization quantiles must satisfy 0 <= lower < upper <= 1")
    out = events.copy()
    for column in (value for value in out if value.startswith("car_")):
        lower, upper = out[column].quantile([lower_quantile, upper_quantile])
        out[column] = out[column].clip(lower, upper)
    return out


def save_car_study(
    events: pd.DataFrame,
    abnormal: pd.DataFrame,
    output_dir: str | Path,
    metadata: dict,
) -> dict[str, pd.DataFrame]:
    """Save tables, a CAAR plot, and machine-readable study metadata."""
    import matplotlib.pyplot as plt

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    summary = summarize_car(events)
    regressions = clustered_sentiment_regressions(events)
    winsorized = winsorize_car_events(events)
    winsorized_summary = summarize_car(winsorized)
    winsorized_regressions = clustered_sentiment_regressions(winsorized)
    caar = cumulative_average_abnormal_returns(abnormal)
    events.to_csv(output / "car_event_results.csv", index=False)
    abnormal.to_csv(output / "car_daily_abnormal_returns.csv", index=False)
    summary.to_csv(output / "car_group_summary.csv", index=False)
    regressions.to_csv(output / "car_sentiment_regressions.csv", index=False)
    winsorized_summary.to_csv(output / "car_winsorized_group_summary.csv", index=False)
    winsorized_regressions.to_csv(output / "car_winsorized_regressions.csv", index=False)
    caar.to_csv(output / "car_caar_paths.csv", index=False)
    with open(output / "car_study_metadata.json", "w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2, default=str)

    colors = {"negative": "#C44E52", "neutral": "#7F7F7F", "positive": "#2A9D8F"}
    fig, axis = plt.subplots(figsize=(8, 5))
    for group_name, group in caar.groupby("sentiment_group"):
        axis.plot(
            group["relative_day"],
            group["caar"] * 100,
            marker="o",
            label=group_name.title(),
            color=colors.get(group_name),
        )
    axis.axhline(0, color="black", linewidth=0.8)
    axis.axvline(0, color="#4C78A8", linewidth=0.8, linestyle="--")
    axis.set(
        title="Cumulative Average Abnormal Returns",
        xlabel="Trading day",
        ylabel="CAAR (%)",
    )
    axis.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(output / "car_caar_by_sentiment.png", dpi=180)
    plt.close(fig)
    return {
        "summary": summary,
        "regressions": regressions,
        "winsorized_summary": winsorized_summary,
        "winsorized_regressions": winsorized_regressions,
        "caar": caar,
    }
