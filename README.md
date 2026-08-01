# Financial NLP Benchmarking for Contextual Sentiment Classification

This repository is an enhanced version of a financial NLP class project originally developed two years ago. The current iteration keeps the original research question while improving the implementation, model comparison, experiment controls, documentation, and financial-validity workflow. It compares:

- An offline financial dictionary baseline
- A TensorFlow Simple RNN trained from scratch
- Pretrained `ProsusAI/finbert`
- Anthropic Claude zero-shot classification (requires `ANTHROPIC_API_KEY`)
- Accuracy, macro-F1, classification reports, and confusion matrices
- Firm-day sentiment aggregation, market-model abnormal returns, and cumulative abnormal returns (CAR)

## Formal results

Financial PhraseBank (`sentences_50agree`), stratified 80/20 split, seed 42, 968 test examples:

| Model | Accuracy | Macro-F1 |
|---|---:|---:|
| FinBERT | 0.8771 | 0.8683 |
| Claude Haiku 4.5 | 0.7541 | 0.7660 |
| Simple RNN | 0.6601 | 0.5083 |
| Financial dictionary | 0.6632 | 0.4817 |

See [the project report](docs/financial_nlp_benchmark_project_report.docx) and [formal experiment record](artifacts/formal/EXPERIMENT.md).

## Project context and current improvements

The original class project explored contextual sentiment classification with a Simple RNN and compared several NLP approaches. This version extends that work into a cleaner project-level benchmark:

- A shared interface evaluates the dictionary model, Simple RNN, FinBERT, and Claude on the same test set.
- RNN tuning uses an inner validation split while the outer test set remains untouched.
- Every run can save row-level predictions, metrics, confusion matrices, and model-comparison tables.
- Claude replaces the earlier ChatGPT-style API experiment and returns structured labels through Anthropic tool use.
- The repository now includes configuration files, a command-line interface, unit tests, formal results, and an implemented CAR analysis module.

## Worked sentiment examples

Financial sentiment is not determined by whether a sentence sounds generally pleasant or unpleasant. The label describes the likely implication for the company:

| Example sentence | Expected label | Reasoning |
|---|---|---|
| “Net income exceeded analyst expectations and management raised guidance.” | Positive | Both earnings surprise and forward guidance imply improved firm prospects. |
| “Operating profit fell sharply because of weak demand.” | Negative | Lower profit and weak demand indicate deteriorating operating performance. |
| “The transaction is expected to close in the third quarter.” | Neutral | The sentence states timing but gives no clear favorable or unfavorable outcome. |
| “Production costs declined by 12%.” | Positive | Although *declined* can sound negative, lower costs can improve margins. Context changes the polarity. |

The last example explains why a dictionary lookup is only a baseline: a contextual model must learn what changed, which entity is affected, and whether the change is economically beneficial.

## 1. Environment

Python 3.12 is recommended. The Apple Framework Python 3.9 build may not load TensorFlow reliably.

```bash
python3 -m venv .venv312
source .venv312/bin/activate
python -m pip install --upgrade pip
pip install -e '.[dev]'
```

Install heavier dependencies as needed:

```bash
pip install -e '.[rnn]'       # TensorFlow Simple RNN
pip install -e '.[finbert]'   # PyTorch and Transformers
pip install -e '.[claude]'    # Anthropic Claude benchmark
pip install -e '.[data]'      # Dataset downloader and yfinance
```

Install everything with `pip install -e '.[all]'`.

## 2. Data

Run the offline smoke test on the 12 synthetic examples included in the repository:

```bash
fin-nlp benchmark --data data/sample_phrasebank.csv --models dictionary
```

Download Financial PhraseBank (all sentences with at least 50% annotator agreement):

```bash
fin-nlp download-data
```

The command creates `data/raw/financial_phrasebank.csv` with `text` and `label` columns. The original corpus is not redistributed by this repository; consult the source dataset for licensing and citation requirements.

## 3. Run the benchmark

```bash
fin-nlp benchmark \
  --data data/raw/financial_phrasebank.csv \
  --models dictionary rnn finbert \
  --output artifacts/formal

export ANTHROPIC_API_KEY="..."
fin-nlp benchmark \
  --data data/raw/financial_phrasebank.csv \
  --models claude \
  --output artifacts/formal
```

Default parameters are in `configs/default.yaml`. Outputs include row-level predictions, JSON metrics, confusion-matrix PNGs, and a model comparison CSV.

The RNN architecture is `TextVectorization -> Embedding -> SimpleRNN -> Dropout -> Dense(3)`. Vocabulary adaptation uses training text only. The train/test split is stratified with a fixed random seed.

### How the four classifiers work

- **Financial dictionary:** counts positive and negative finance terms, with a short negation window. A positive total score maps to positive sentiment, a negative score maps to negative sentiment, and zero maps to neutral. It is transparent but cannot reliably resolve syntax or context.
- **Simple RNN:** converts tokens into learned embedding vectors and updates a hidden state as it reads the sentence. Conceptually, `h_t = tanh(W_x x_t + W_h h_(t-1) + b)`. The final representation is passed through a three-class softmax. This teaches sequence modeling from scratch, but the small dataset limits generalization.
- **FinBERT:** uses Transformer self-attention to relate every token to the rest of the sentence. Because it was pretrained and fine-tuned on financial language, it recognizes domain-specific relationships such as lower costs being favorable and lower revenue being unfavorable.
- **Claude:** receives the sentence and classification instructions without task-specific training. A forced tool schema restricts the response to exactly one of the three labels for each input, making zero-shot output easier to validate.

### How to read the evaluation metrics

Accuracy is the percentage of all test sentences classified correctly. Macro-F1 calculates an F1 score for each class and averages the three values equally, so weak performance on the smaller positive or negative classes cannot be hidden by the majority neutral class. A confusion matrix shows the true class by row and the predicted class by column, revealing which labels a model systematically confuses.

Run the leakage-safe RNN grid search:

```bash
python scripts/run_rnn_grid_search.py
```

The outer test set remains isolated. Hyperparameters are selected using an inner split of the outer training data.

## 4. CAR event study

The input CSV must contain one security-day observation per event with these columns:

```text
event_id,relative_day,stock_return,market_return
```

Returns use decimal notation (`0.01` means 1%). The default market-model estimation window is `[-120, -21]`:

```text
stock_return = alpha + beta * market_return + error
abnormal_return = stock_return - expected_return
CAR[a,b] = sum(abnormal_return_t), t in [a,b]
```

For example, if the market model predicts a stock return of 0.8% but the observed return is 1.5%, the abnormal return is 0.7%. If abnormal returns over a three-day window are 0.7%, -0.2%, and 0.4%, then the three-day CAR is 0.9%. CAR therefore measures return performance beyond what the market model would normally expect.

Run the analysis:

```bash
fin-nlp car --returns data/processed/event_returns.csv
```

The default event window is `[-5, 5]`; all parameters are configurable in YAML. A rigorous sentiment-predictability study should merge event-level CAR with sentiment and estimate `CAR ~ sentiment + controls + fixed effects`, using at least firm-clustered standard errors and controls for overlapping events, look-ahead bias, and multiple testing.

## 5. Tests

```bash
pytest
```

## Repository structure

```text
configs/default.yaml        Experiment parameters
data/sample_phrasebank.csv  Offline smoke-test data
src/fin_nlp/data.py         Validation, download, and stratified splitting
src/fin_nlp/models.py       Unified interface for four models
src/fin_nlp/evaluation.py   Metrics and confusion matrices
src/fin_nlp/car.py          Firm-day aggregation and CAR
src/fin_nlp/cli.py          Command-line interface
scripts/                    Experiment and model-tuning utilities
tests/                      Unit tests
```

## Experiment controls and implementation notes

- The formal dataset contains 4,846 raw examples and 4,840 examples after exact deduplication.
- Dataset SHA-256: `979019ddb1882c0a5e6b7da4cf06603fd3dbcf413142f8dfb38c16966b462c2d`.
- Claude uses the pinned `claude-haiku-4-5-20251001` model ID.
- API keys are read from environment variables and must never be committed.
- PhraseBank has no ticker or timestamp fields, so the CAR implementation is tested but no synthetic CAR result is reported as a formal finding.

## Citation

A formal paper should cite the original Financial PhraseBank publication and the FinBERT model card. Record model versions, download dates, random seeds, hardware, and API model snapshots in the experiment log.
