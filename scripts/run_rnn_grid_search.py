"""Tune Simple RNN only inside the outer training split."""

import argparse
import itertools
import json
from pathlib import Path

import pandas as pd
import yaml
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split

from fin_nlp.data import load_phrasebank, stratified_split
from fin_nlp.models import SimpleRNNModel
from fin_nlp.repro import set_seed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--output", default="artifacts/formal/rnn_grid_search.csv")
    args = parser.parse_args()
    with open(args.config, encoding="utf-8") as handle:
        config = yaml.safe_load(handle)

    seed = config["seed"]
    set_seed(seed)
    data_cfg = config["data"]
    frame = load_phrasebank(data_cfg["path"], data_cfg["text_column"], data_cfg["label_column"])
    outer_train, _ = stratified_split(frame, data_cfg["test_size"], seed)
    train, validation = train_test_split(
        outer_train,
        test_size=0.2,
        random_state=seed,
        stratify=outer_train["label"],
    )

    fixed = config["models"]["rnn"]
    grid = {
        "embedding_dim": [32, 64],
        "units": [32, 64],
        "dropout": [0.2, 0.5],
    }
    rows = []
    for values in itertools.product(*grid.values()):
        params = dict(zip(grid, values))
        set_seed(seed)
        model = SimpleRNNModel(
            vocabulary_size=fixed["vocabulary_size"],
            sequence_length=fixed["sequence_length"],
            **params,
        )
        model.fit(
            train["text"],
            train["label"],
            epochs=fixed["epochs"],
            batch_size=fixed["batch_size"],
            verbose=0,
        )
        predictions = model.predict(validation["text"])
        row = {
            **params,
            "accuracy": accuracy_score(validation["label"], predictions),
            "macro_f1": f1_score(validation["label"], predictions, average="macro"),
        }
        rows.append(row)
        print(json.dumps(row))

    results = pd.DataFrame(rows).sort_values(["macro_f1", "accuracy"], ascending=False)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(output, index=False)
    (output.parent / "rnn_best_params.json").write_text(
        json.dumps(results.iloc[0].to_dict(), indent=2), encoding="utf-8"
    )
    print("\nBest configuration")
    print(results.head(1).to_string(index=False))


if __name__ == "__main__":
    main()
