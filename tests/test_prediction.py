"""Tests for training choices, prediction and explanations.

Small models are trained on artificial numbers here, only to check that the
CODE is correct. Those numbers never appear in any reported result.
"""

import json

import joblib
import numpy as np
import pandas as pd
import pytest
import sklearn

from src import config
from src.evaluate import score
from src.explain import explain_row, global_importance
from src.feature_extraction import FEATURE_NAMES, InvalidURLError
from src.predict import ModelNotReadyError, Predictor, risk_level
from src.train import build_models, choose_threshold

MODEL_FEATURES = [name for name in FEATURE_NAMES if name not in config.EXCLUDED_FROM_MODEL]


@pytest.fixture(scope="module")
def trained():
    """The three real pipelines, fitted on artificial data."""
    rng = np.random.default_rng(0)
    features = pd.DataFrame(rng.integers(0, 30, (600, len(MODEL_FEATURES))).astype(float),
                            columns=MODEL_FEATURES)
    labels = (features["url_length"] + 3 * features["num_suspicious_words"] > 60).astype(int)
    return {name: pipeline.fit(features, labels) for name, pipeline in build_models().items()}


@pytest.fixture
def predictor(trained, tmp_path, monkeypatch):
    for name, pipeline in trained.items():
        joblib.dump(pipeline, tmp_path / f"{name}.joblib")
    metadata = {"sklearn_version": sklearn.__version__, "features": MODEL_FEATURES,
                "selected_model": "random_forest",
                "models": {name: {"threshold": 0.5} for name in trained}}
    (tmp_path / "metadata.json").write_text(json.dumps(metadata))
    monkeypatch.setattr(config, "MODELS_DIR", tmp_path)
    monkeypatch.setattr(config, "METADATA_FILE", tmp_path / "metadata.json")
    return Predictor()


@pytest.mark.parametrize("name", ["logistic_regression", "decision_tree", "random_forest"])
def test_prediction_is_complete_and_repeatable(predictor, name):
    first = predictor.predict("example.com/login", name)
    assert 0 <= first.probability <= 1
    assert "100%" not in first.probability_text
    assert first.is_phishing == (first.probability >= first.threshold)
    assert first == predictor.predict("example.com/login", name)


@pytest.mark.parametrize("name", ["logistic_regression", "decision_tree", "random_forest"])
def test_contributions_add_up_to_the_model_output(predictor, name):
    result = predictor.predict("http://a-b.example.com/login/verify?x=%20", name)
    explanation = result.explanation
    total = explanation["baseline"] + sum(c["contribution"] for c in explanation["contributions"])
    if explanation["unit"] == "log-odds":
        total = 1 / (1 + np.exp(-total))
    assert total == pytest.approx(result.probability, abs=1e-6)


def test_importance_covers_model_features(trained):
    for pipeline in trained.values():
        assert set(global_importance(pipeline)) <= set(MODEL_FEATURES)


def test_invalid_input_and_unknown_model(predictor):
    with pytest.raises(InvalidURLError):
        predictor.predict("not a url")
    with pytest.raises(ValueError, match="Unknown model"):
        predictor.predict("example.com", "neural_network")


def test_other_sklearn_version_is_refused(predictor):
    metadata = json.loads(config.METADATA_FILE.read_text())
    metadata["sklearn_version"] = "0.0.1"
    config.METADATA_FILE.write_text(json.dumps(metadata))
    with pytest.raises(ModelNotReadyError, match="Retrain"):
        Predictor()


def test_missing_models_give_instructions(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "METADATA_FILE", tmp_path / "missing.json")
    with pytest.raises(ModelNotReadyError, match="src.train"):
        Predictor()


def test_threshold_respects_false_positive_limit():
    labels = np.array([0] * 100 + [1] * 100)
    probabilities = np.concatenate([np.linspace(0, 0.6, 100), np.linspace(0.4, 1, 100)])
    threshold, recall, fpr = choose_threshold(labels, probabilities, max_fpr=0.05)
    assert fpr <= 0.05
    assert recall == (probabilities[100:] >= threshold).mean()


def test_metrics_by_hand():
    result = score([0, 0, 0, 1, 1], [0.1, 0.2, 0.9, 0.8, 0.3], threshold=0.5)
    assert result["confusion_matrix"] == [[2, 1], [1, 1]]
    assert result["recall"] == 0.5 and result["precision"] == 0.5
    assert result["accuracy"] == pytest.approx(0.6)


def test_risk_levels():
    assert [risk_level(p, 0.5) for p in (0.1, 0.3, 0.6, 0.9)] == ["Low", "Moderate", "Elevated", "High"]
