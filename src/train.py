"""Train three classifiers, choose their thresholds, and select the best one.

Run:  python -m src.train

Only the TRAINING data is read here. The test set stays untouched until
src/evaluate.py, so no choice made in this file can be influenced by it.
"""

from __future__ import annotations

import json
import logging
import platform
import time
from datetime import datetime, timezone

import joblib
import numpy as np
import sklearn
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import VarianceThreshold
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from src import config
from src.data_preprocessing import load_processed, model_features

logger = logging.getLogger(__name__)


def build_models() -> dict[str, Pipeline]:
    """The three pipelines, not yet trained.

    Preprocessing lives INSIDE each pipeline, so during cross-validation it is
    fitted on the training folds only. This is what prevents data leakage.
    """
    seed = config.RANDOM_STATE
    models = {
        "logistic_regression": Pipeline([
            ("select", VarianceThreshold()),  # drops features that never change
            # Lengths and counts have a few huge values; log1p tames them.
            ("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
            ("scale", StandardScaler()),
            ("model", LogisticRegression(max_iter=2000, random_state=seed)),
        ]),
        # Trees compare one feature with one cut-off at a time, so they need no
        # scaling. Limiting depth/leaf size stops them memorising the data.
        "decision_tree": Pipeline([
            ("select", VarianceThreshold()),
            ("model", DecisionTreeClassifier(max_depth=14, min_samples_leaf=40, random_state=seed)),
        ]),
        "random_forest": Pipeline([
            ("select", VarianceThreshold()),
            ("model", RandomForestClassifier(n_estimators=150, min_samples_leaf=10,
                                             max_features="sqrt", n_jobs=-1, random_state=seed)),
        ]),
    }
    for pipeline in models.values():
        pipeline.set_output(transform="pandas")  # keep feature names between steps
    return models


def choose_threshold(labels, probabilities, max_fpr: float = config.MAX_FALSE_POSITIVE_RATE):
    """Best recall that keeps the false positive rate within ``max_fpr``.

    Returns (threshold, recall, false positive rate).
    """
    fpr, recall, thresholds = roc_curve(labels, probabilities)
    allowed = np.flatnonzero((fpr <= max_fpr) & np.isfinite(thresholds))
    if len(allowed) == 0:
        raise ValueError("No threshold satisfies the false-positive limit.")
    best = allowed[np.argmax(recall[allowed])]
    return float(thresholds[best]), float(recall[best]), float(fpr[best])


def train_all() -> dict:
    """Cross-validate, tune thresholds, fit and save all models."""
    train = load_processed(config.TRAIN_FILE)
    features, labels, groups = model_features(train), train["label"], train["domain"]
    folds = StratifiedGroupKFold(config.CV_FOLDS, shuffle=True, random_state=config.RANDOM_STATE)

    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    results = {}
    for name, pipeline in build_models().items():
        started = time.perf_counter()
        # Every training URL is scored by a model that did not see its website.
        probabilities = cross_val_predict(
            clone(pipeline), features, labels, groups=groups, cv=folds, method="predict_proba"
        )[:, 1]
        threshold, recall, fpr = choose_threshold(labels, probabilities)
        pipeline.fit(features, labels)
        joblib.dump(pipeline, config.MODELS_DIR / f"{name}.joblib", compress=3)
        results[name] = {
            "threshold": threshold,
            "cv_recall": recall,
            "cv_false_positive_rate": fpr,
            "cv_roc_auc": float(roc_auc_score(labels, probabilities)),
        }
        logger.info("%-20s CV recall %.3f at %.1f%% false positives, AUC %.3f, threshold %.3f (%.0fs)",
                    name, recall, fpr * 100, results[name]["cv_roc_auc"], threshold,
                    time.perf_counter() - started)

    # All models obey the same false-alarm limit, so recall decides fairly.
    selected = max(results, key=lambda name: results[name]["cv_recall"])
    metadata = {
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "python_version": platform.python_version(),
        "sklearn_version": sklearn.__version__,
        "random_state": config.RANDOM_STATE,
        "training_rows": len(train),
        "features": list(features.columns),
        "selection_rule": (
            f"highest cross-validated recall with at most "
            f"{config.MAX_FALSE_POSITIVE_RATE:.0%} false positives"
        ),
        "selected_model": selected,
        "models": results,
    }
    config.METADATA_FILE.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    logger.info("Selected model: %s", selected)
    return metadata


if __name__ == "__main__":
    config.setup_logging()
    try:
        train_all()
    except FileNotFoundError as error:
        raise SystemExit(str(error)) from error
