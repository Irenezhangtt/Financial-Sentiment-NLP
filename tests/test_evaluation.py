from fin_nlp.evaluation import evaluate_predictions


def test_metrics():
    metrics = evaluate_predictions(["positive", "negative", "neutral"], ["positive", "neutral", "neutral"])
    assert metrics["accuracy"] == 2 / 3
    assert len(metrics["confusion_matrix"]) == 3

