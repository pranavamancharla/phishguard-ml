"""Three experiments that test whether the headline results can be trusted.

Run:  python -m src.experiments

1. Split:    how much does an ordinary random split inflate the score?
2. Ablation: what if the two excluded features were given to the model?
3. External: how well does the model do on a different dataset?

These are for understanding only. No result here changes the saved models.
"""

from __future__ import annotations

import json
import logging

import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import train_test_split

from src import config
from src.data_preprocessing import (
    LABELS,
    add_features,
    clean_dataset,
    download_file,
    load_processed,
    model_features,
)
from src.evaluate import score
from src.feature_extraction import FEATURE_NAMES
from src.predict import ModelNotReadyError, Predictor

logger = logging.getLogger(__name__)

# Dataset of Sahingoz et al. (2019), doi.org/10.1016/j.eswa.2018.09.029.
# Its repository states no licence, so it is only downloaded for this test and
# must not be committed or redistributed.
EXTERNAL_NAME = "Sahingoz et al. (2019)"
EXTERNAL_URL = (
    "https://raw.githubusercontent.com/ebubekirbbr/pdd/"
    "90b394d8f9fb5d5dc48400e8bf46b001ce42999f/input"
)
EXTERNAL_FILES = {
    "legitimate": ("data_legitimate_36400.json",
                   "5e8fbcc88d6ba25f46bd85ed48d8aed9f56e2afc9deb712d13496112b8158ab4"),
    "phishing": ("data_phishing_37175.json",
                 "c513d1f11b0ce159d43a23b465af2a65f752c6f65a816c2a8084f2a2adf2ebf6"),
}
KEPT = ("threshold", "accuracy", "precision", "recall", "f1", "roc_auc", "false_positive_rate")


def _score(pipeline, data: pd.DataFrame, columns: list[str], threshold: float) -> dict:
    full = score(data["label"], pipeline.predict_proba(data[columns])[:, 1], threshold)
    return {key: round(full[key], 4) for key in KEPT} | {"rows": len(data)}


def load_external(known_domains: set[str]) -> pd.DataFrame:
    """The external dataset without any website the model was trained on."""
    frames = []
    for label, (name, expected_hash) in EXTERNAL_FILES.items():
        path = config.RAW_DIR / "external" / name
        download_file(f"{EXTERNAL_URL}/{name}", path, expected_hash)
        urls = json.loads(path.read_text(encoding="utf-8"))
        frames.append(pd.DataFrame({"label": label, "url": urls}))
    data, _ = clean_dataset(pd.concat(frames, ignore_index=True))
    return add_features(data[~data["domain"].isin(known_domains)])


def run_experiments() -> dict:
    predictor = Predictor()
    name = predictor.selected_model
    saved = predictor.model(name)
    threshold = predictor.metadata["models"][name]["threshold"]
    train, test = load_processed(config.TRAIN_FILE), load_processed(config.TEST_FILE)
    columns = list(model_features(train).columns)

    def refit(data: pd.DataFrame, chosen: list[str]):
        pipeline = clone(saved)
        if "n_jobs" in pipeline[-1].get_params():
            pipeline[-1].set_params(n_jobs=-1)
        return pipeline.fit(data[chosen], data["label"])

    logger.info("Experiment 1: random split versus split by website")
    everything = pd.concat([train, test], ignore_index=True)
    random_train, random_test = train_test_split(
        everything, test_size=len(test), stratify=everything["label"],
        random_state=config.RANDOM_STATE,
    )
    results = {
        "model": name,
        "split": {
            "by_website": _score(saved, test, columns, threshold),
            "random": _score(refit(random_train, columns), random_test, columns, threshold),
        },
    }

    logger.info("Experiment 2: ablations")
    external = load_external(set(train["domain"]))
    variants = {
        "submitted model": columns,
        "adding has_https": [c for c in FEATURE_NAMES if c in columns or c == "has_https"],
        "adding num_subdomains": [c for c in FEATURE_NAMES if c in columns or c == "num_subdomains"],
    }
    results["ablation"], results["external"] = {}, {"name": EXTERNAL_NAME}
    for variant, chosen in variants.items():
        pipeline = saved if chosen == columns else refit(train, chosen)
        results["ablation"][variant] = {
            "same_dataset": _score(pipeline, test, chosen, threshold),
            "external_dataset": _score(pipeline, external, chosen, threshold),
        }

    logger.info("Experiment 3: where do the false alarms come from?")
    for dataset_name, data in (("same_dataset", test), ("external_dataset", external)):
        legitimate = data[data["label"] == LABELS["legitimate"]]
        flagged = saved.predict_proba(legitimate[columns])[:, 1] >= threshold
        has_subdomain = (legitimate["num_subdomains"] > 0).to_numpy()
        results["external"][dataset_name] = {
            "legitimate_with_subdomain_share": round(float(has_subdomain.mean()), 4),
            "false_positive_rate_with_subdomain": round(float(flagged[has_subdomain].mean()), 4),
            "false_positive_rate_without_subdomain": round(float(flagged[~has_subdomain].mean()), 4),
        }
    config.EXPERIMENTS_FILE.write_text(json.dumps(results, indent=2), encoding="utf-8")
    logger.info("Results saved in %s", config.EXPERIMENTS_FILE)
    return results


if __name__ == "__main__":
    config.setup_logging()
    try:
        print(json.dumps(run_experiments(), indent=2))
    except (FileNotFoundError, ModelNotReadyError, RuntimeError) as error:
        raise SystemExit(str(error)) from error
