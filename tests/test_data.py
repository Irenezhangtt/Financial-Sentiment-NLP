import pandas as pd

from fin_nlp.data import load_phrasebank, stratified_split


def test_loading_and_split(tmp_path):
    path = tmp_path / "data.csv"
    pd.DataFrame({"text": [f"sample {i}" for i in range(15)], "label": ["negative", "neutral", "positive"] * 5}).to_csv(path, index=False)
    frame = load_phrasebank(path)
    train, test = stratified_split(frame, test_size=0.4, seed=7)
    assert len(train) == 9 and len(test) == 6
    assert set(test.label) == {"negative", "neutral", "positive"}

