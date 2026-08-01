import argparse
from pathlib import Path

import pandas as pd
import yaml

from .car import analyze_events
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
    frame = load_phrasebank(args.data or data_cfg["path"], data_cfg["text_column"], data_cfg["label_column"])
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
        pd.DataFrame({"text": test["text"], "actual": test["label"], "predicted": predicted}).to_csv(Path(args.output) / f"{name}_predictions.csv", index=False)
    table = comparison_table(results)
    table.to_csv(Path(args.output) / "model_comparison.csv", index=False)
    print(table.to_string(index=False))


def car(args):
    cfg = load_config(args.config)["car"]
    frame = pd.read_csv(args.returns)
    results = analyze_events(frame, tuple(cfg["event_window"]), tuple(cfg["estimation_window"]), cfg["min_estimation_observations"])
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(args.output, index=False)
    print(results.to_string(index=False))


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
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()

