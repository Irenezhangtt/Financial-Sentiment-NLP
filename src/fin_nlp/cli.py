import argparse
from pathlib import Path

import pandas as pd
import yaml

from .car import analyze_events
from .car_study import (
    aggregate_news_events,
    build_event_return_panel,
    classify_news,
    download_adjusted_closes,
    estimate_event_cars,
    load_news_dataset,
    save_car_study,
)
from .data import download_phrasebank, load_phrasebank, stratified_split
from .evaluation import comparison_table, evaluate_predictions, save_evaluation
from .models import SimpleRNNModel, create_model
from .repro import set_seed


def load_config(path):
    with open(path, encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def benchmark(args):
    cfg = load_config(args.config)
    set_seed(cfg["seed"])
    data_cfg = cfg["data"]
    frame = load_phrasebank(
        args.data or data_cfg["path"], data_cfg["text_column"], data_cfg["label_column"]
    )
    train, test = stratified_split(frame, data_cfg["test_size"], cfg["seed"])
    results = {}
    for name in args.models:
        model_cfg = cfg["models"].get(name, {}).copy()
        fit_cfg = {}
        if name == "rnn":
            for key in ("epochs", "batch_size"):
                fit_cfg[key] = model_cfg.pop(key)
        model = create_model(name, model_cfg)
        if isinstance(model, SimpleRNNModel):
            model.fit(train["text"], train["label"], **fit_cfg)
        predicted = model.predict(test["text"])
        metrics = evaluate_predictions(test["label"], predicted)
        results[name] = metrics
        save_evaluation(metrics, args.output, name)
        pd.DataFrame(
            {"text": test["text"], "actual": test["label"], "predicted": predicted}
        ).to_csv(Path(args.output) / f"{name}_predictions.csv", index=False)
    table = comparison_table(results)
    table.to_csv(Path(args.output) / "model_comparison.csv", index=False)
    print(table.to_string(index=False))


def car(args):
    cfg = load_config(args.config)["car"]
    frame = pd.read_csv(args.returns)
    results = analyze_events(
        frame,
        tuple(cfg["event_window"]),
        tuple(cfg["estimation_window"]),
        cfg["min_estimation_observations"],
    )
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(args.output, index=False)
    print(results.to_string(index=False))


def car_study(args):
    cfg = load_config(args.config)
    car_cfg = cfg["car"]
    study_cfg = cfg["car_study"]
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    classified_path = output / "car_classified_news.csv"
    if args.use_cached_classifications and classified_path.exists():
        classified = pd.read_csv(classified_path, parse_dates=["published_at"])
    else:
        news = load_news_dataset(args.dataset, args.split)
        if args.max_articles:
            news = news.sort_values("published_at", ascending=False).head(args.max_articles)
        model_cfg = cfg["models"].get(args.model, {}).copy()
        classified = classify_news(news, args.model, model_cfg)
        classified.to_csv(classified_path, index=False)
    events = aggregate_news_events(classified, study_cfg["sentiment_threshold"])
    price_path = Path(args.price_cache)
    if args.use_cached_prices and price_path.exists():
        prices = pd.read_csv(price_path, index_col=0, parse_dates=True)
    else:
        start = pd.Timestamp(events["news_date"].min()) - pd.Timedelta(days=220)
        end = pd.Timestamp(events["news_date"].max()) + pd.Timedelta(days=30)
        prices = download_adjusted_closes(
            events["ticker"].tolist(), start, end, study_cfg["market_ticker"]
        )
        price_path.parent.mkdir(parents=True, exist_ok=True)
        prices.to_csv(price_path)
    metadata, daily = build_event_return_panel(
        events,
        prices,
        study_cfg["market_ticker"],
        tuple(study_cfg["relative_range"]),
        study_cfg["align_next_trading_day"],
    )
    event_windows = tuple(tuple(window) for window in study_cfg["event_windows"])
    event_results, abnormal = estimate_event_cars(
        metadata,
        daily,
        tuple(car_cfg["estimation_window"]),
        event_windows,
        car_cfg["min_estimation_observations"],
    )
    tables = save_car_study(
        event_results,
        abnormal,
        output,
        {
            "dataset": args.dataset,
            "dataset_split": args.split,
            "sentiment_model": args.model,
            "market_ticker": study_cfg["market_ticker"],
            "event_alignment": "first trading day strictly after publication date",
            "estimation_window": car_cfg["estimation_window"],
            "event_windows": study_cfg["event_windows"],
            "classified_articles": len(classified),
            "analyzed_events": len(event_results),
            "analyzed_tickers": event_results["ticker"].nunique(),
        },
    )
    print("\nCAR group summary\n", tables["summary"].to_string(index=False))
    print(
        "\nTicker-clustered regressions\n", tables["regressions"].to_string(index=False)
    )
    print(
        "\n1%/99% winsorized regressions\n",
        tables["winsorized_regressions"].to_string(index=False),
    )


def main():
    parser = argparse.ArgumentParser(prog="fin-nlp")
    sub = parser.add_subparsers(dest="command", required=True)
    fetch = sub.add_parser("download-data")
    fetch.add_argument("--output", default="data/raw/financial_phrasebank.csv")
    fetch.add_argument("--split", default="sentences_50agree")
    fetch.set_defaults(func=lambda a: print(download_phrasebank(a.output, a.split)))
    bench = sub.add_parser("benchmark")
    bench.add_argument("--config", default="configs/default.yaml")
    bench.add_argument("--data")
    bench.add_argument("--models", nargs="+", default=["dictionary"])
    bench.add_argument("--output", default="artifacts")
    bench.set_defaults(func=benchmark)
    event = sub.add_parser("car")
    event.add_argument("--config", default="configs/default.yaml")
    event.add_argument("--returns", required=True)
    event.add_argument("--output", default="artifacts/car_results.csv")
    event.set_defaults(func=car)
    study = sub.add_parser("car-study")
    study.add_argument("--config", default="configs/default.yaml")
    study.add_argument(
        "--dataset", default="KrossKinetic/SP500-Financial-News-Articles-Time-Series"
    )
    study.add_argument("--split", default="train")
    study.add_argument(
        "--model", choices=["dictionary", "finbert", "claude"], default="finbert"
    )
    study.add_argument("--output", default="artifacts/car_study")
    study.add_argument(
        "--price-cache", default="data/processed/car_adjusted_closes.csv"
    )
    study.add_argument("--max-articles", type=int)
    study.add_argument("--use-cached-classifications", action="store_true")
    study.add_argument("--use-cached-prices", action="store_true")
    study.set_defaults(func=car_study)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
