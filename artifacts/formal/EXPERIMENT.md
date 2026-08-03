# Formal experiment record

Classification run date: 2026-08-01 (America/Los_Angeles)<br>
CAR study run date: 2026-08-02 (America/Los_Angeles)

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

## Empirical CAR study

### Data and alignment

- News dataset: `KrossKinetic/SP500-Financial-News-Articles-Time-Series` (MIT license)
- News period: December 2006 through April 2024
- Headlines classified by `ProsusAI/finbert`: 4,589
- Events with sufficient price history: 4,050 across 448 tickers
- Sentiment groups: 812 negative, 2,496 neutral, and 742 positive
- Market proxy: SPY
- Prices: auto-adjusted Yahoo Finance daily closes
- Event date: first trading day strictly after the recorded publication date
- Market-model estimation window: `[-120, -21]`, minimum 60 observations
- CAR windows: `[0,0]`, `[0,1]`, and `[0,5]`

### Main results

| Window | Negative mean CAR | Neutral mean CAR | Positive mean CAR | Sentiment beta | Ticker-clustered p-value |
|---|---:|---:|---:|---:|---:|
| `[0,0]` | -0.093% | +0.028% | +0.226% | +0.165% | 0.011 |
| `[0,1]` | -0.164% | +0.003% | +0.297% | +0.235% | 0.002 |
| `[0,5]` | +0.008% | -0.019% | -0.057% | -0.064% | 0.603 |

The regression is `CAR = intercept + beta × sentiment`, with sentiment coded as negative = -1, neutral = 0, and positive = +1. Standard errors are clustered by ticker.

### Robustness check

After clipping each CAR outcome at its 1st and 99th percentiles, the `[0,1]` coefficient remains positive and significant (`beta = +0.150%`, `p = 0.015`). The `[0,0]` coefficient becomes marginal (`p = 0.064`), and `[0,5]` remains insignificant (`p = 0.500`). The two-day association is the most robust result.

## Limitations

PhraseBank is used only for classifier benchmarking; the CAR study necessarily uses a separate ticker-linked news dataset. The news source has publication dates but no exact UTC times, includes multi-company headlines, and contains roughly ten selected articles per company rather than a complete news stream. Same-ticker events may overlap, and the pre-event CAAR divergence suggests that some headlines follow price-moving developments. The findings are exploratory associations, not causal evidence or a trading recommendation.
