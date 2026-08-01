from __future__ import annotations

import re
from abc import ABC, abstractmethod
from collections.abc import Iterable
from typing import ClassVar

import numpy as np

LABELS = ["negative", "neutral", "positive"]


class SentimentModel(ABC):
    @abstractmethod
    def predict(self, texts: Iterable[str]) -> list[str]:
        raise NotImplementedError


class DictionaryModel(SentimentModel):
    POSITIVE: ClassVar[set[str]] = {
        "beat", "benefit", "better", "boost", "gain", "grew", "growth", "improve", "increase",
        "outperform", "profit", "profitable", "record", "rise", "rose", "strong", "surge", "upgraded",
    }
    NEGATIVE: ClassVar[set[str]] = {
        "decline", "decrease", "downgraded", "fall", "fell", "failure", "loss", "miss", "negative",
        "pressure", "reduce", "risk", "suspend", "weak", "warn", "worse", "restructuring",
    }
    NEGATORS: ClassVar[set[str]] = {"not", "no", "never", "without", "hardly"}

    def __init__(self, negation_window: int = 3):
        self.negation_window = negation_window

    def score(self, text: str) -> float:
        tokens = re.findall(r"[a-z]+", text.lower())
        score = 0.0
        for i, token in enumerate(tokens):
            polarity = int(token in self.POSITIVE) - int(token in self.NEGATIVE)
            if polarity and any(t in self.NEGATORS for t in tokens[max(0, i - self.negation_window):i]):
                polarity *= -1
            score += polarity
        return score

    def predict(self, texts: Iterable[str]) -> list[str]:
        return ["positive" if (s := self.score(t)) > 0 else "negative" if s < 0 else "neutral" for t in texts]


class SimpleRNNModel(SentimentModel):
    def __init__(self, vocabulary_size=10000, sequence_length=80, embedding_dim=64, units=64, dropout=0.2):
        self.config = {"vocabulary_size": vocabulary_size, "sequence_length": sequence_length, "embedding_dim": embedding_dim, "units": units, "dropout": dropout}
        self.vectorizer = None
        self.model = None

    def build(self):
        try:
            import tensorflow as tf
        except ImportError as exc:
            raise RuntimeError("TensorFlow is required: pip install -e '.[rnn]'") from exc
        c = self.config
        self.vectorizer = tf.keras.layers.TextVectorization(max_tokens=c["vocabulary_size"], output_mode="int", output_sequence_length=c["sequence_length"])
        self.model = tf.keras.Sequential([
            tf.keras.Input(shape=(1,), dtype=tf.string), self.vectorizer,
            tf.keras.layers.Embedding(c["vocabulary_size"], c["embedding_dim"], mask_zero=True),
            tf.keras.layers.SimpleRNN(c["units"]), tf.keras.layers.Dropout(c["dropout"]),
            tf.keras.layers.Dense(3, activation="softmax"),
        ])
        self.model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
        return self

    def fit(self, texts, labels, epochs=8, batch_size=32, validation_split=0.15, verbose=1):
        if self.model is None:
            self.build()
        x = np.asarray(list(texts), dtype=object)
        y = np.asarray([LABELS.index(v) for v in labels])
        self.vectorizer.adapt(x)
        self.model.fit(x, y, epochs=epochs, batch_size=batch_size, validation_split=validation_split, callbacks=[__import__("tensorflow").keras.callbacks.EarlyStopping(patience=2, restore_best_weights=True)], verbose=verbose)
        return self

    def predict(self, texts: Iterable[str]) -> list[str]:
        if self.model is None:
            raise RuntimeError("Call fit before predict")
        probabilities = self.model.predict(np.asarray(list(texts), dtype=object), verbose=0)
        return [LABELS[i] for i in probabilities.argmax(axis=1)]


class FinBERTModel(SentimentModel):
    def __init__(self, model_name="ProsusAI/finbert", batch_size=16):
        self.model_name, self.batch_size, self._pipeline = model_name, batch_size, None

    def _load(self):
        try:
            from transformers import pipeline
        except ImportError as exc:
            raise RuntimeError("Transformers is required: pip install -e '.[finbert]'") from exc
        self._pipeline = pipeline(
            "text-classification",
            model=self.model_name,
            tokenizer=self.model_name,
            framework="pt",
        )

    def predict(self, texts: Iterable[str]) -> list[str]:
        if self._pipeline is None:
            self._load()
        outputs = self._pipeline(list(texts), batch_size=self.batch_size, truncation=True)
        return [str(x["label"]).lower() for x in outputs]


class ClaudeModel(SentimentModel):
    def __init__(self, model="claude-haiku-4-5-20251001", batch_size=20):
        try:
            from anthropic import Anthropic
        except ImportError as exc:
            raise RuntimeError("Anthropic SDK is required: pip install -e '.[claude]'") from exc
        self.client, self.model, self.batch_size = Anthropic(), model, batch_size

    def predict(self, texts: Iterable[str]) -> list[str]:
        predictions = []
        items = list(texts)
        for start in range(0, len(items), self.batch_size):
            batch = items[start:start + self.batch_size]
            numbered = "\n".join(f"{index}: {text}" for index, text in enumerate(batch))
            response = self.client.messages.create(
                model=self.model,
                max_tokens=max(256, len(batch) * 24),
                system=(
                    "Classify the contextual financial sentiment toward the company in each text. "
                    "Use negative, neutral, or positive. Return exactly one result for every index."
                ),
                messages=[{"role": "user", "content": numbered}],
                tools=[{
                    "name": "submit_classifications",
                    "description": "Submit the financial sentiment classifications.",
                    "input_schema": {
                        "type": "object",
                        "properties": {
                            "results": {
                                "type": "array",
                                "items": {
                                    "type": "object",
                                    "properties": {
                                        "index": {"type": "integer"},
                                        "label": {"type": "string", "enum": LABELS},
                                    },
                                    "required": ["index", "label"],
                                    "additionalProperties": False,
                                },
                            },
                        },
                        "required": ["results"],
                        "additionalProperties": False,
                    },
                }],
                tool_choice={"type": "tool", "name": "submit_classifications"},
            )
            tool_uses = [block for block in response.content if block.type == "tool_use"]
            if len(tool_uses) != 1:
                raise ValueError("Claude did not return exactly one classification tool call")
            results = sorted(tool_uses[0].input["results"], key=lambda item: item["index"])
            if [item["index"] for item in results] != list(range(len(batch))):
                raise ValueError("Claude returned missing or duplicate classification indices")
            predictions.extend(item["label"] for item in results)
        return predictions


def create_model(name: str, config: dict | None = None) -> SentimentModel:
    config = config or {}
    classes = {"dictionary": DictionaryModel, "rnn": SimpleRNNModel, "finbert": FinBERTModel, "claude": ClaudeModel}
    if name not in classes:
        raise ValueError(f"Unknown model {name!r}; choose from {sorted(classes)}")
    return classes[name](**config)
