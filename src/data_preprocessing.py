"""Download, clean, explore and split the dataset.

Run:  python -m src.data_preprocessing           (150,000 URLs)
      python -m src.data_preprocessing --full    (every URL, slower)

This script downloads the dataset *text files*. It never visits the URLs that
are listed inside them.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import urllib.error
import urllib.request
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from src import config
from src.feature_extraction import (
    FEATURE_NAMES,
    InvalidURLError,
    extract_feature_frame,
    parse_url,
    split_domain,
)

logger = logging.getLogger(__name__)

LABELS = {"legitimate": 0, "phishing": 1}  # phishing is the "positive" class


def file_sha256(path: Path) -> str:
    """Fingerprint of a file's content."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def download_file(url: str, target: Path, expected_sha256: str) -> None:
    """Download ``url`` to ``target`` unless a verified copy is already there."""
    if target.exists() and file_sha256(target) == expected_sha256:
        logger.info("Already downloaded: %s", target.name)
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".part")
    logger.info("Downloading %s ...", target.name)
    try:
        with urllib.request.urlopen(url, timeout=60) as response:
            temporary.write_bytes(response.read())
    except (urllib.error.URLError, TimeoutError, ConnectionError) as error:
        temporary.unlink(missing_ok=True)
        raise RuntimeError(
            f"Could not download {url} ({error}). Check your internet connection, or "
            f"download the file in a browser and save it as {target}."
        ) from error
    if file_sha256(temporary) != expected_sha256:
        temporary.unlink()
        raise RuntimeError(f"{target.name} is incomplete or has changed. Please try again.")
    temporary.replace(target)


def download_dataset() -> list[Path]:
    """Download the DEPHIDES files and return their paths."""
    paths = []
    for name, expected_hash in config.DATASET_FILES.items():
        path = config.RAW_DIR / name
        download_file(f"{config.DATASET_BASE_URL}/{name}", path, expected_hash)
        paths.append(path)
    return paths


def load_raw_dataset(paths: list[Path]) -> pd.DataFrame:
    """Read lines of ``label<TAB>url`` into a frame with columns label, url."""
    rows = []
    for path in paths:
        with path.open(encoding="utf-8", errors="replace") as file:
            for line in file:
                # A few lines use spaces instead of a tab, so split on either.
                parts = line.strip().split(maxsplit=1)
                rows.append(parts if len(parts) == 2 else (None, None))
    return pd.DataFrame(rows, columns=["label", "url"])


def _describe_url(url: str) -> tuple[str, str] | None:
    """(normalised URL, registered domain), or None if it cannot be parsed."""
    try:
        parsed = parse_url(url)
    except InvalidURLError:
        return None
    return parsed.normalised, split_domain(parsed.hostname)[1]


def clean_dataset(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Handle missing values, encode labels and remove duplicates.

    Returns the clean data (url, label, domain) and a count of removed rows.
    """
    counts = {"raw_rows": len(raw)}
    data = raw.dropna(subset=["label", "url"]).copy()
    data["label"] = data["label"].map(LABELS)
    data = data.dropna(subset=["label"]).astype({"label": int})
    counts["missing_or_unlabelled"] = counts["raw_rows"] - len(data)

    described = data["url"].map(_describe_url)
    usable = described.notna()
    counts["unparseable"] = int((~usable).sum())
    data, described = data[usable].copy(), described[usable]
    data["key"] = [key for key, _ in described]
    data["domain"] = [domain for _, domain in described]

    # The same address filed under both labels cannot be trusted: drop it.
    conflicting = data.groupby("key")["label"].transform("nunique") > 1
    counts["conflicting_labels"] = int(conflicting.sum())
    data = data[~conflicting]

    before = len(data)
    # Compared after normalisation, so http://a.com/ and https://www.a.com match.
    data = data.drop_duplicates("key")
    counts["duplicates"] = before - len(data)
    counts["clean_rows"] = len(data)
    return data[["url", "label", "domain"]].reset_index(drop=True), counts


def sample_dataset(data: pd.DataFrame, size: int | None) -> pd.DataFrame:
    """Take a random sample that keeps the class proportions."""
    if size is None or size >= len(data):
        return data
    sampled = data.groupby("label").sample(
        frac=size / len(data), random_state=config.RANDOM_STATE
    )
    return sampled.sort_index().reset_index(drop=True)


def split_by_domain(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Stratified train/test split that never splits up a website.

    An ordinary random split would put pages of the same phishing site in both
    sets. The model could then recognise sites it has already seen, and the
    test score would be too optimistic.
    """
    splitter = StratifiedGroupKFold(
        n_splits=config.TEST_FOLDS, shuffle=True, random_state=config.RANDOM_STATE
    )
    train_rows, test_rows = next(splitter.split(data, data["label"], groups=data["domain"]))
    return (
        data.iloc[train_rows].reset_index(drop=True),
        data.iloc[test_rows].reset_index(drop=True),
    )


def add_features(data: pd.DataFrame) -> pd.DataFrame:
    """Append the URL features. Each row is computed from its own URL only."""
    return pd.concat([data.reset_index(drop=True), extract_feature_frame(data["url"])], axis=1)


def summarise(train: pd.DataFrame, test: pd.DataFrame, counts: dict[str, int]) -> dict:
    """Facts about the data, shown in the app and the README."""
    by_class = train.groupby("label")
    return {
        "name": config.DATASET_NAME,
        "licence": config.DATASET_LICENCE,
        "page": config.DATASET_PAGE,
        "paper": config.DATASET_PAPER,
        "cleaning": counts,
        "used_rows": len(train) + len(test),
        "train": {"rows": len(train), "phishing": int(train["label"].sum())},
        "test": {"rows": len(test), "phishing": int(test["label"].sum())},
        "train_https_share": {
            name: round(float(by_class["has_https"].mean()[code]), 4)
            for name, code in LABELS.items()
        },
        "train_feature_medians": {
            name: by_class[FEATURE_NAMES].median().loc[code].round(4).to_dict()
            for name, code in LABELS.items()
        },
    }


def prepare_dataset(sample_size: int | None = config.SAMPLE_SIZE) -> dict:
    """Run every step and save train.csv, test.csv and the summary."""
    from src import plots  # imported here so prediction never needs matplotlib

    data, counts = clean_dataset(load_raw_dataset(download_dataset()))
    logger.info("Cleaning: %s", counts)
    data = sample_dataset(data, sample_size)
    train, test = split_by_domain(data)
    logger.info("Extracting %d features from %d URLs ...", len(FEATURE_NAMES), len(data))
    train, test = add_features(train), add_features(test)

    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    train.to_csv(config.TRAIN_FILE, index=False)
    test.to_csv(config.TEST_FILE, index=False)
    summary = summarise(train, test, counts)
    config.DATASET_SUMMARY_FILE.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Explore the TRAINING data only: looking at test data influences decisions.
    plots.save(plots.class_distribution(train["label"]), "class_distribution")
    plots.save(plots.correlation_heatmap(train[FEATURE_NAMES]), "correlation_heatmap")
    logger.info("Train: %d rows, test: %d rows, saved in %s", len(train), len(test),
                config.PROCESSED_DIR)
    return summary


def load_processed(path: Path) -> pd.DataFrame:
    """Load train.csv or test.csv with a helpful message if it is missing."""
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run first: python -m src.data_preprocessing")
    return pd.read_csv(path)


def model_features(data: pd.DataFrame) -> pd.DataFrame:
    """The columns the models may use (see config.EXCLUDED_FROM_MODEL)."""
    return data[[name for name in FEATURE_NAMES if name not in config.EXCLUDED_FROM_MODEL]]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--full", action="store_true", help="use every URL (slower)")
    arguments = parser.parse_args()
    config.setup_logging()
    prepare_dataset(None if arguments.full else config.SAMPLE_SIZE)


if __name__ == "__main__":
    main()
