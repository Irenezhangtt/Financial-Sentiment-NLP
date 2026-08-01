import json
from collections.abc import Iterable
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

LABELS = ["negative", "neutral", "positive"]


def evaluate_predictions(y_true: Iterable[str], y_pred: Iterable[str]) -> dict:
    true, pred = list(y_true), list(y_pred)
    return {
        "accuracy": float(accuracy_score(true, pred)),
        "macro_f1": float(f1_score(true, pred, labels=LABELS, average="macro", zero_division=0)),
        "classification_report": classification_report(true, pred, labels=LABELS, output_dict=True, zero_division=0),
        "confusion_matrix": confusion_matrix(true, pred, labels=LABELS).tolist(),
        "labels": LABELS,
    }


def save_evaluation(metrics: dict, output_dir: str, model_name: str) -> None:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{model_name}_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    sns.heatmap(metrics["confusion_matrix"], annot=True, fmt="d", cmap="Blues", xticklabels=LABELS, yticklabels=LABELS, ax=ax)
    ax.set(xlabel="Predicted", ylabel="Actual", title=f"{model_name} confusion matrix")
    fig.tight_layout()
    fig.savefig(out / f"{model_name}_confusion_matrix.png", dpi=180)
    plt.close(fig)


def comparison_table(results: dict[str, dict]) -> pd.DataFrame:
    return pd.DataFrame([{"model": name, "accuracy": value["accuracy"], "macro_f1": value["macro_f1"]} for name, value in results.items()]).sort_values("macro_f1", ascending=False)
