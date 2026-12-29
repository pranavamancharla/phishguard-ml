"""Explain the models: overall importance and reasons for one prediction.

Logistic Regression: contribution = coefficient x scaled feature value, in
log-odds. Trees: walk from the root to the leaf and credit every change in
probability to the feature that caused the split; a forest averages its trees.

In both cases   baseline + sum(contributions) = the model's output
exactly, which the unit tests check. These numbers describe how the MODEL
behaves. They do not prove that a characteristic causes phishing.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline


def _tree_contributions(tree, row: np.ndarray) -> tuple[float, np.ndarray]:
    """(root probability, contribution per feature) for one decision tree."""
    structure = tree.tree_
    # Share of phishing URLs at each node. Dividing also supports older
    # scikit-learn versions, which stored counts rather than shares.
    values = structure.value[:, 0, :]
    phishing_share = values[:, 1] / values.sum(axis=1)
    contributions = np.zeros(row.shape[1])
    node = 0
    while structure.children_left[node] != -1:  # -1 marks a leaf
        feature = structure.feature[node]
        goes_left = row[0, feature] <= structure.threshold[node]
        child = structure.children_left[node] if goes_left else structure.children_right[node]
        contributions[feature] += phishing_share[child] - phishing_share[node]
        node = child
    return float(phishing_share[0]), contributions


def explain_row(pipeline: Pipeline, row: pd.DataFrame) -> dict:
    """Explain one prediction.

    Returns the baseline, the unit ("log-odds" or "probability") and the
    contributions sorted by strength.
    """
    model = pipeline[-1]
    prepared = pipeline[:-1].transform(row)
    names = list(prepared.columns)

    if isinstance(model, LogisticRegression):
        baseline, unit = float(model.intercept_[0]), "log-odds"
        contributions = model.coef_[0] * prepared.to_numpy()[0]
    else:
        unit = "probability"
        # Trees compare 32-bit numbers internally, so do the same here.
        values = prepared.to_numpy(dtype=np.float32)
        trees = getattr(model, "estimators_", [model])
        parts = [_tree_contributions(tree, values) for tree in trees]
        baseline = float(np.mean([base for base, _ in parts]))
        contributions = np.mean([part for _, part in parts], axis=0)

    items = [
        {"feature": name, "value": float(row[name].iloc[0]), "contribution": float(amount)}
        for name, amount in zip(names, contributions)
    ]
    items.sort(key=lambda item: abs(item["contribution"]), reverse=True)
    return {"baseline": baseline, "unit": unit, "contributions": items}


def global_importance(pipeline: Pipeline) -> dict[str, float]:
    """Impurity importance for trees; signed coefficients for Logistic Regression."""
    model = pipeline[-1]
    names = pipeline[:-1].get_feature_names_out()
    scores = model.coef_[0] if isinstance(model, LogisticRegression) else model.feature_importances_
    return {str(name): float(score) for name, score in zip(names, scores)}


def shap_available() -> bool:
    """SHAP is optional: see requirements-optional.txt."""
    try:
        import shap  # noqa: F401
    except ImportError:
        return False
    return True


def shap_contributions(pipeline: Pipeline, row: pd.DataFrame) -> list[dict]:
    """SHAP values (towards phishing) for a tree-based model."""
    import shap

    model = pipeline[-1]
    if isinstance(model, LogisticRegression):
        raise ValueError("SHAP is only wired up for the tree-based models.")
    prepared = pipeline[:-1].transform(row)
    values = np.asarray(shap.TreeExplainer(model).shap_values(prepared))[0, :, 1]
    items = [
        {"feature": name, "value": float(row[name].iloc[0]), "contribution": float(value)}
        for name, value in zip(prepared.columns, values)
    ]
    return sorted(items, key=lambda item: abs(item["contribution"]), reverse=True)
