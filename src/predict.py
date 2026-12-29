"""Score a URL with the saved models.

Run:  python -m src.predict "example.com/login"
"""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import dataclass

import joblib
import pandas as pd
import sklearn

from src import config
from src.explain import explain_row
from src.feature_extraction import InvalidURLError, extract_features, validate_for_scanning

logger = logging.getLogger(__name__)


class ModelNotReadyError(RuntimeError):
    """Raised when models are missing or were made by another scikit-learn."""


@dataclass(frozen=True)
class Prediction:
    url: str
    model_name: str
    is_phishing: bool
    probability: float  # the model's ESTIMATE that the URL is phishing
    threshold: float
    risk_level: str
    features: dict[str, float]
    explanation: dict

    @property
    def probability_text(self) -> str:
        """Rounded so that an estimate never looks like a certainty."""
        if self.probability > 0.99:
            return "over 99%"
        if self.probability < 0.01:
            return "under 1%"
        return f"{self.probability:.0%}"

    @property
    def label(self) -> str:
        return ("Potentially malicious / phishing" if self.is_phishing
                else "Potentially legitimate / benign")


def risk_level(probability: float, threshold: float) -> str:
    """Translate a probability into four levels around the decision threshold."""
    if probability >= (1 + threshold) / 2:
        return "High"
    if probability >= threshold:
        return "Elevated"
    if probability >= threshold / 2:
        return "Moderate"
    return "Low"


class Predictor:
    """Loads the saved models once and scores URLs with them."""

    def __init__(self) -> None:
        if not config.METADATA_FILE.exists():
            raise ModelNotReadyError("No trained models found. Run: python -m src.train")
        self.metadata = json.loads(config.METADATA_FILE.read_text(encoding="utf-8"))
        saved_with = self.metadata["sklearn_version"]
        if saved_with != sklearn.__version__:
            # Saved models are only guaranteed to work with the same version.
            raise ModelNotReadyError(
                f"The models were saved with scikit-learn {saved_with}, but you have "
                f"{sklearn.__version__}. Retrain them with: python -m src.data_preprocessing "
                "and then: python -m src.train"
            )
        self._models: dict = {}

    @property
    def model_names(self) -> list[str]:
        return list(self.metadata["models"])

    @property
    def selected_model(self) -> str:
        return self.metadata["selected_model"]

    def model(self, name: str):
        """Load a pipeline from disk the first time it is needed."""
        if name not in self.metadata["models"]:
            raise ValueError(f"Unknown model '{name}'. Choose from {self.model_names}.")
        if name not in self._models:
            path = config.MODELS_DIR / f"{name}.joblib"
            if not path.exists():
                raise ModelNotReadyError(f"{path.name} is missing. Run: python -m src.train")
            pipeline = joblib.load(path)
            if "n_jobs" in pipeline[-1].get_params():
                pipeline[-1].set_params(n_jobs=1)  # faster when scoring one URL
            self._models[name] = pipeline
        return self._models[name]

    def predict(self, url: str, model_name: str | None = None) -> Prediction:
        """Analyse the text of one URL. The URL is never opened.

        Raises:
            InvalidURLError: if ``url`` is not a usable web address.
        """
        name = model_name or self.selected_model
        validate_for_scanning(url)
        features = extract_features(url)
        row = pd.DataFrame([features])[self.metadata["features"]]
        pipeline = self.model(name)
        probability = float(pipeline.predict_proba(row)[0, 1])
        threshold = self.metadata["models"][name]["threshold"]
        return Prediction(
            url=url.strip(),
            model_name=name,
            is_phishing=probability >= threshold,
            probability=probability,
            threshold=threshold,
            risk_level=risk_level(probability, threshold),
            features=features,
            explanation=explain_row(pipeline, row),
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("url")
    parser.add_argument("--model", choices=["logistic_regression", "decision_tree", "random_forest"])
    arguments = parser.parse_args()
    config.setup_logging(logging.WARNING)
    try:
        result = Predictor().predict(arguments.url, arguments.model)
    except (InvalidURLError, ModelNotReadyError) as error:
        raise SystemExit(f"Error: {error}") from error
    print(f"Result      : {result.label}")
    print(f"Probability : {result.probability_text} (flagged from {result.threshold:.0%})")
    print(f"Risk level  : {result.risk_level}")
    print(f"Model       : {result.model_name}")
    print("Main reasons (+ towards phishing, - towards legitimate):")
    for item in result.explanation["contributions"][:6]:
        print(f"  {item['contribution']:+.3f}  {item['feature']} = {item['value']:g}")
    print("This is an estimate from the URL's text, not a guarantee.")


if __name__ == "__main__":
    main()
