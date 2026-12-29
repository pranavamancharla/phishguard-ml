"""Measure the trained models once on the held-out test set.

Run:  python -m src.evaluate
"""

from __future__ import annotations

import json
import logging

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from src import config, plots
from src.data_preprocessing import load_processed, model_features
from src.explain import global_importance
from src.predict import ModelNotReadyError, Predictor

logger = logging.getLogger(__name__)


def score(labels, probabilities, threshold: float) -> dict:
    """All metrics of one model at one decision threshold."""
    labels, probabilities = np.asarray(labels), np.asarray(probabilities)
    predicted = (probabilities >= threshold).astype(int)
    matrix = confusion_matrix(labels, predicted, labels=[0, 1])
    true_negative, false_positive, false_negative, true_positive = (int(n) for n in matrix.ravel())
    recall = true_positive / (true_positive + false_negative)
    fpr = false_positive / (false_positive + true_negative)
    # Precision depends on how common phishing is. Test data is about 45%
    # phishing; this estimates precision if only 1 URL in 100 were phishing.
    caught, false_alarms = 0.01 * recall, 0.99 * fpr
    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(labels, predicted)),
        "precision": float(precision_score(labels, predicted, zero_division=0)),
        "recall": recall,
        "f1": float(f1_score(labels, predicted, zero_division=0)),
        "roc_auc": float(roc_auc_score(labels, probabilities)),
        "false_positive_rate": fpr,
        "false_negatives": false_negative,
        "false_positives": false_positive,
        "brier_score": float(brier_score_loss(labels, probabilities)),
        "precision_if_1pct_phishing": caught / (caught + false_alarms) if caught else 0.0,
        "confusion_matrix": matrix.tolist(),
    }


def curves(labels, probabilities, points: int = 200) -> dict:
    """ROC and threshold curves, thinned out so the JSON file stays small."""
    fpr, tpr, _ = roc_curve(labels, probabilities)
    grid = np.linspace(0, 1, points)
    labels, probabilities = np.asarray(labels), np.asarray(probabilities)
    thresholds = np.linspace(0, 1, 101)
    phishing, legitimate = probabilities[labels == 1], probabilities[labels == 0]
    return {
        "roc_curve": {"fpr": grid.round(4).tolist(),
                      "tpr": np.interp(grid, fpr, tpr).round(4).tolist()},
        "threshold_curve": {
            "threshold": thresholds.round(2).tolist(),
            "recall": [round(float((phishing >= t).mean()), 4) for t in thresholds],
            "false_positive_rate": [round(float((legitimate >= t).mean()), 4) for t in thresholds],
        },
    }


def evaluate_all() -> dict:
    """Evaluate every saved model; write metrics.json and all charts."""
    test = load_processed(config.TEST_FILE)
    features, labels = model_features(test), test["label"]
    predictor = Predictor()

    metrics = {}
    for name in predictor.model_names:
        pipeline = predictor.model(name)
        probabilities = pipeline.predict_proba(features)[:, 1]
        threshold = predictor.metadata["models"][name]["threshold"]
        metrics[name] = {
            **score(labels, probabilities, threshold),
            "at_default_threshold": score(labels, probabilities, 0.5),
            **curves(labels, probabilities),
            "importance": global_importance(pipeline),
        }
        logger.info(
            "%-20s recall %.3f | precision %.3f | F1 %.3f | accuracy %.3f | AUC %.3f | missed %d",
            name, *(metrics[name][k] for k in
                    ("recall", "precision", "f1", "accuracy", "roc_auc", "false_negatives")))

    report = {
        "trained_at": predictor.metadata["trained_at"],
        "test_rows": len(test),
        "selected_model": predictor.selected_model,
        "selection_rule": predictor.metadata["selection_rule"],
        "models": metrics,
    }
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    config.METRICS_FILE.write_text(json.dumps(report, indent=1), encoding="utf-8")

    plots.save(plots.model_comparison(metrics), "model_comparison")
    plots.save(plots.confusion_matrices(metrics), "confusion_matrices")
    plots.save(plots.roc_curves(metrics), "roc_curves")
    selected = predictor.selected_model
    plots.save(plots.threshold_tradeoff(metrics[selected], selected), "threshold_tradeoff")
    for name, values in metrics.items():
        plots.save(plots.feature_importance(values["importance"], name), f"feature_importance_{name}")
    return report


if __name__ == "__main__":
    config.setup_logging()
    try:
        evaluate_all()
    except (FileNotFoundError, ModelNotReadyError) as error:
        raise SystemExit(str(error)) from error
