# Formal experiment record

Run date: 2026-08-01 (America/Los_Angeles)

## Data

- Dataset: Financial PhraseBank, `sentences_50agree`
- Downloaded through Hugging Face `datasets`
- Raw rows: 4,846
- Usable rows after exact duplicate removal: 4,840
- Label counts: neutral 2,873; positive 1,363; negative 604
- CSV SHA-256: `979019ddb1882c0a5e6b7da4cf06603fd3dbcf413142f8dfb38c16966b462c2d`
- Outer split: stratified 80/20, random seed 42
- Test observations: 968

## Results

| Model | Accuracy | Macro-F1 |
|---|---:|---:|
| FinBERT (`ProsusAI/finbert`) | 0.8771 | 0.8683 |
| Claude (`claude-haiku-4-5-20251001`) | 0.7541 | 0.7660 |
| Simple RNN | 0.6601 | 0.5083 |
| Dictionary baseline | 0.6632 | 0.4817 |

## RNN model selection

The outer test set was excluded from tuning. The outer training split was divided again using a stratified 80/20 inner split. Eight combinations were evaluated:

- embedding dimension: 32, 64
- RNN units: 32, 64
- dropout: 0.2, 0.5

The selected configuration was embedding dimension 32, 32 units, and dropout 0.2. Its inner-validation macro-F1 was 0.4820. The model was then retrained on the outer training data with early stopping and evaluated once on the outer test set.

## Runtime

- Python 3.12.13
- TensorFlow 2.21.0
- PyTorch 2.13.0
- Transformers 4.57.6
- scikit-learn 1.9.0
- NumPy 2.5.1
- pandas 2.3.3
- Hardware backend used by FinBERT: Apple MPS

The original Apple Framework Python 3.9 environment was rejected after TensorFlow consistently aborted during import with a native mutex error. The formal neural-model runs use the isolated `.venv312` environment.

## Limitations

The PhraseBank sentences are not a firm-day news panel and do not contain ticker/date identifiers. Therefore, the CAR module is implemented and unit-tested, but a genuine CAR predictability result cannot be estimated from PhraseBank alone. That stage requires a separate timestamped, entity-linked news corpus plus stock and market returns. No synthetic CAR result is reported as a formal finding.
