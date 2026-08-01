from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

LABELS = ("negative", "neutral", "positive")


def normalize_label(value) -> str:
    mapping = {0: "negative", 1: "neutral", 2: "positive", "0": "negative", "1": "neutral", "2": "positive"}
    label = mapping.get(value, str(value).strip().lower())
    if label not in LABELS:
        raise ValueError(f"Unsupported label {value!r}; expected one of {LABELS}")
    return label


def load_phrasebank(path: str, text_column: str = "text", label_column: str = "label") -> pd.DataFrame:
    frame = pd.read_csv(path)
    missing = {text_column, label_column} - set(frame.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    out = frame[[text_column, label_column]].rename(columns={text_column: "text", label_column: "label"})
    out = out.dropna().drop_duplicates().reset_index(drop=True)
    out["text"] = out["text"].astype(str).str.strip()
    out["label"] = out["label"].map(normalize_label)
    return out[out["text"].ne("")].reset_index(drop=True)


def stratified_split(frame: pd.DataFrame, test_size: float = 0.2, seed: int = 42) -> tuple[pd.DataFrame, pd.DataFrame]:
    train, test = train_test_split(frame, test_size=test_size, random_state=seed, stratify=frame["label"])
    return train.reset_index(drop=True), test.reset_index(drop=True)


def download_phrasebank(output: str, split: str = "sentences_50agree") -> Path:
    """Download Financial PhraseBank through Hugging Face datasets."""
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise RuntimeError("Install the data extra: pip install -e '.[data]'") from exc
    dataset = load_dataset("financial_phrasebank", split, trust_remote_code=True)["train"]
    names = dataset.features["label"].names
    frame = dataset.to_pandas().rename(columns={"sentence": "text"})
    frame["label"] = frame["label"].map(lambda i: names[int(i)])
    destination = Path(output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    frame[["text", "label"]].to_csv(destination, index=False)
    return destination

