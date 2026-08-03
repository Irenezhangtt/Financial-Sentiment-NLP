# Financial NLP Benchmarking for Contextual Sentiment Classification

## 1. The project in one minute

Financial language is highly contextual. A word such as *declined* may describe bad news when revenue declines, but good news when production costs decline. This project asks:

> How well can different NLP methods identify whether a financial sentence is negative, neutral, or positive?

Four approaches are evaluated on the same Financial PhraseBank test set:

1. A transparent financial dictionary baseline
2. A TensorFlow Simple RNN trained from scratch
3. Finance-domain pretrained FinBERT
4. Anthropic Claude used as a zero-shot classifier

FinBERT produces the strongest overall result. Claude ranks second and is especially effective at recognizing negative statements, while the RNN and dictionary serve as useful educational baselines.

This repository is an enhanced version of a financial NLP class project originally developed two years ago. The current version improves the original work with a unified benchmark, cleaner experiment controls, Claude integration, saved evaluation artifacts, tests, documentation, and a cumulative abnormal return (CAR) analysis module.

## 2. Why context matters

The target label represents the likely implication of a sentence for the company—not whether an individual word sounds positive or negative.

| Financial sentence | Label | Interpretation |
|---|---|---|
| “Net income exceeded analyst expectations and management raised guidance.” | Positive | Earnings and the forward outlook both improved. |
| “Operating profit fell sharply because of weak demand.” | Negative | Profitability and demand deteriorated. |
| “The transaction is expected to close in the third quarter.” | Neutral | The sentence provides timing but no clear economic direction. |
| “Production costs declined by 12%.” | Positive | Lower costs may increase profit margins, even though *declined* often appears negative. |

Consider two sentences containing the same verb:

- **“Revenue declined by 12%.” → Negative** because the company sold less.
- **“Operating costs declined by 12%.” → Positive** because the company may retain more profit.

A word-counting method sees similar vocabulary. A contextual model tries to identify *what* declined and *why that change matters*.

## 3. Research design

### Dataset

The formal experiment uses Financial PhraseBank `sentences_50agree`:

- 4,846 raw sentences
- 4,840 sentences after exact deduplication
- Three labels: negative, neutral, and positive
- Stratified 80/20 split with random seed 42
- 968 examples in the final test set

The test set remains isolated during development. RNN hyperparameters are selected with an inner validation split created only from the outer training data. Vocabulary adaptation also uses training text only.

### Model comparison

| Model | Main idea | Strength | Limitation |
|---|---|---|---|
| Financial dictionary | Add scores for positive and negative finance terms, with short-range negation handling | Fast, offline, and interpretable | Cannot reliably understand syntax or context |
| Simple RNN | Learn token embeddings and process a sentence sequentially | Demonstrates neural sequence modeling from scratch | Small training data leads to overfitting |
| FinBERT | Apply Transformer self-attention learned from financial language | Strong domain understanding and balanced predictions | Heavier local dependencies |
| Claude | Classify from instructions without task-specific training | Strong zero-shot reasoning and easy API use | Cost, small nondeterminism, and prompt sensitivity |

### Technical intuition

**Dictionary baseline.** Each recognized positive term contributes a positive score and each negative term contributes a negative score. A score above zero becomes positive, below zero becomes negative, and zero becomes neutral. For example, *profit increased* may score positively, but a simple dictionary can struggle with *costs decreased* unless that exact economic relationship is encoded.

**Simple RNN.** `TextVectorization` converts words to token IDs, and an embedding layer learns a dense vector for each token. The RNN reads the vectors in sequence and updates a hidden state:

```text
h_t = tanh(W_x x_t + W_h h_(t-1) + b)
```

The final hidden representation passes through dropout and a three-class softmax. Training adjusts the weights so that the probability of the correct class increases.

**FinBERT.** Transformer self-attention allows each token to use information from every other token in the sentence. FinBERT has already learned language patterns and has been specialized for financial text, helping it distinguish relationships such as lower costs being favorable and lower revenue being unfavorable.

**Claude.** Claude performs zero-shot classification: PhraseBank examples are not used to update the model. The prompt defines the task, while forced tool use and a JSON Schema require exactly one valid label for each input index.

## 4. Results

| Rank | Model | Accuracy | Macro-F1 |
|---:|---|---:|---:|
| 1 | FinBERT | 0.8771 | 0.8683 |
| 2 | Claude Haiku 4.5 | 0.7541 | 0.7660 |
| 3 | Simple RNN | 0.6601 | 0.5083 |
| 4 | Financial dictionary | 0.6632 | 0.4817 |

### How to interpret the metrics

- **Accuracy** is the percentage of all test sentences classified correctly.
- **Macro-F1** calculates F1 separately for negative, neutral, and positive examples, then gives the three classes equal weight. It exposes weak minority-class performance that accuracy may hide.
- **Confusion matrices** place true classes in rows and predicted classes in columns. Off-diagonal values show which labels the model confuses.

### Main findings

1. **Financial domain knowledge matters.** FinBERT leads both metrics because its pretrained representations are adapted to financial language.
2. **Claude is strong but more directional.** It correctly identifies 120 of 121 negative examples, but labels 154 neutral examples as positive. Its interpretation is less conservative than PhraseBank's neutral standard.
3. **Accuracy alone can be misleading.** The dictionary slightly exceeds the RNN in accuracy, yet its lower macro-F1 reveals weaker recognition of minority classes.
4. **Training from scratch is data-hungry.** The Simple RNN learns useful patterns but overfits this relatively small dataset and remains below the pretrained models.

Detailed metrics, confusion matrices, and methodology are available in the [project report](docs/financial_nlp_benchmark_project_report.docx) and [formal experiment record](artifacts/formal/EXPERIMENT.md).

## 5. CAR study: from sentiment to financial validity

High classification accuracy does not automatically imply that a signal predicts stock returns. The CAR module provides the next stage of the research pipeline:

```text
Financial news
    → sentence sentiment
    → firm-day sentiment score
    → expected stock return
    → abnormal return
    → cumulative abnormal return (CAR)
```

The market model estimates the return normally expected from market exposure:

```text
stock_return = alpha + beta × market_return + error
abnormal_return = stock_return - expected_return
CAR[a,b] = sum of abnormal returns from day a through day b
```

**Worked example:** if expected return is 0.8% and observed return is 1.5%, abnormal return is `1.5% - 0.8% = 0.7%`. If three event-window abnormal returns are 0.7%, -0.2%, and 0.4%, the three-day CAR is 0.9%.

### Empirical study design

Financial PhraseBank contains no tickers or timestamps, so the economic-validity study uses the MIT-licensed [`KrossKinetic/SP500-Financial-News-Articles-Time-Series`](https://huggingface.co/datasets/KrossKinetic/SP500-Financial-News-Articles-Time-Series) dataset. It provides ticker-linked headlines and publication dates from 2006–2024.

1. FinBERT classifies 4,589 real financial headlines.
2. Headlines are aggregated to one sentiment score per ticker and publication date.
3. Each event is aligned to the **first trading day strictly after publication** because the source does not provide precise publication times. This conservative rule reduces look-ahead bias.
4. Auto-adjusted stock prices and SPY prices are used to calculate daily returns.
5. For each event, the market model is fitted over trading days `[-120, -21]` with at least 60 valid observations.
6. CAR is calculated for `[0,0]`, `[0,1]`, and `[0,5]`. The sentiment coefficient is estimated with ticker-clustered standard errors.

After price-history and estimation-window requirements, the final sample contains **4,050 events across 448 stocks**: 812 negative, 2,496 neutral, and 742 positive.

### CAR results

| Window | Negative mean CAR | Neutral mean CAR | Positive mean CAR | Sentiment coefficient | Clustered p-value |
|---|---:|---:|---:|---:|---:|
| `[0,0]` | -0.093% | +0.028% | +0.226% | +0.165% | 0.011 |
| `[0,1]` | -0.164% | +0.003% | +0.297% | +0.235% | 0.002 |
| `[0,5]` | +0.008% | -0.019% | -0.057% | -0.064% | 0.603 |

![CAAR paths by sentiment](artifacts/formal/car_caar_by_sentiment.png)

### Interpretation

- Positive news is followed by statistically significant positive abnormal returns on day 0 and over days `[0,1]`.
- The regression coefficient measures the average CAR change for a one-unit increase in sentiment (`negative = -1`, `neutral = 0`, `positive = 1`). The positive coefficients for `[0,0]` and `[0,1]` remain significant when standard errors are clustered by ticker.
- The relationship disappears over `[0,5]`. The evidence is consistent with a short-lived market reaction, not persistent one-week return predictability.
- After winsorizing each CAR outcome at the 1st and 99th percentiles, the `[0,1]` coefficient remains significant (`β = +0.150%`, `p = 0.015`), while `[0,0]` becomes marginal (`p = 0.064`) and `[0,5]` remains insignificant. The two-day result is therefore the most robust finding.
- The CAAR figure shows movement before event day 0, especially for positive and negative groups. This pre-trend is a warning that news can follow price-moving developments and that date-only alignment cannot fully identify causal timing.
- This is an exploratory class-project result rather than a trading claim. Publication times are unavailable, some articles discuss multiple firms, events can overlap, and the dataset is a small non-random sample of roughly ten articles per company.

Aggregate result files are stored in `artifacts/formal/`. Large row-level news and return files remain excluded from Git and can be regenerated with the command below.

## 6. Run the project

### Step 1 — Create the environment

Python 3.12 is recommended. The Apple Framework Python 3.9 build may not load TensorFlow reliably.

```bash
python3 -m venv .venv312
source .venv312/bin/activate
python -m pip install --upgrade pip
pip install -e '.[dev]'
```

Install only the model dependencies you need:

```bash
pip install -e '.[rnn]'       # TensorFlow Simple RNN
pip install -e '.[finbert]'   # PyTorch and Transformers
pip install -e '.[claude]'    # Anthropic Claude
pip install -e '.[data]'      # Dataset download and yfinance
```

Use `pip install -e '.[all]'` to install everything.

### Step 2 — Try the offline example

The repository includes 12 synthetic sentences for a quick smoke test:

```bash
fin-nlp benchmark \
  --data data/sample_phrasebank.csv \
  --models dictionary
```

### Step 3 — Download Financial PhraseBank

```bash
fin-nlp download-data
```

This creates `data/raw/financial_phrasebank.csv` with `text` and `label` columns. The original corpus is not redistributed in this repository; consult the source dataset for licensing and citation requirements.

### Step 4 — Run the local models

```bash
fin-nlp benchmark \
  --data data/raw/financial_phrasebank.csv \
  --models dictionary rnn finbert \
  --output artifacts/formal
```

### Step 5 — Run Claude

```bash
export ANTHROPIC_API_KEY="..."

fin-nlp benchmark \
  --data data/raw/financial_phrasebank.csv \
  --models claude \
  --output artifacts/formal
```

The API key is read from the environment and is never written to project outputs. Claude uses the pinned `claude-haiku-4-5-20251001` model ID.

### Step 6 — Inspect outputs

Each benchmark can produce:

- Row-level prediction CSV files
- JSON accuracy, macro-F1, and classification reports
- Confusion-matrix PNG files
- A combined model-comparison CSV

Default parameters are stored in `configs/default.yaml`.

### Optional — RNN grid search

```bash
python scripts/run_rnn_grid_search.py
```

The script chooses hyperparameters on an inner validation split and evaluates the selected model once on the isolated outer test set.

### Optional — CAR analysis

The return file must contain `event_id`, `relative_day`, `stock_return`, and `market_return`. Returns use decimal notation, so `0.01` means 1%.

```bash
fin-nlp car --returns data/processed/event_returns.csv
```

The default market-model estimation window is `[-120, -21]`, and the default event window is `[-5, 5]`. Both are configurable in YAML.

### Run the complete empirical CAR study

```bash
fin-nlp car-study --output artifacts/car_study
```

This command downloads the public ticker-linked news dataset, classifies headlines with FinBERT, downloads stock and SPY prices, constructs event-time returns, estimates CAR, runs grouped tests and ticker-clustered regressions, and creates the CAAR chart. The first run saves local classification and price caches. Reuse them with:

```bash
fin-nlp car-study \
  --output artifacts/car_study \
  --use-cached-classifications \
  --use-cached-prices
```

## 7. Tests

```bash
pytest
```

The current test suite covers data preparation, model behavior, evaluation, firm-day aggregation, and CAR calculations.

## 8. Repository map

```text
configs/default.yaml        Experiment parameters
data/sample_phrasebank.csv  Offline demonstration data
src/fin_nlp/data.py         Loading, validation, and stratified splitting
src/fin_nlp/models.py       Unified interface for four classifiers
src/fin_nlp/evaluation.py   Metrics and confusion matrices
src/fin_nlp/car.py          Firm-day aggregation and CAR calculations
src/fin_nlp/cli.py          Command-line interface
scripts/                    RNN tuning and experiment utilities
artifacts/formal/           Formal metrics and experiment records
tests/                      Unit tests
```

## 9. Scope and next steps

Current limitations include the small sentence-level dataset, majority-neutral class distribution, one fixed test split, limited RNN hyperparameter search, and Claude API cost and nondeterminism.

The most valuable next extension is a higher-coverage news panel with exact UTC timestamps and stronger entity-level relevance labels. That would allow same-day versus after-hours alignment, removal of overlapping events, richer controls, and more reliable robustness checks across time periods and event windows.

## Citation and experiment controls

A formal paper should cite the original Financial PhraseBank publication and the FinBERT model card. The experiment record should preserve dataset hashes, model versions, random seeds, download dates, hardware, and API model snapshots. The formal dataset SHA-256 is `979019ddb1882c0a5e6b7da4cf06603fd3dbcf413142f8dfb38c16966b462c2d`.
