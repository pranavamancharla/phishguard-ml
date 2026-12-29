"""Central settings: every path and tunable constant lives here.

Paths are built from this file's own location, so the project works from any
folder on any computer. Nothing else in the code contains a hardcoded path.
"""

from __future__ import annotations

import logging
from pathlib import Path

# --- Paths -------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

TRAIN_FILE = PROCESSED_DIR / "train.csv"
TEST_FILE = PROCESSED_DIR / "test.csv"
DATASET_SUMMARY_FILE = REPORTS_DIR / "dataset_summary.json"
METADATA_FILE = MODELS_DIR / "metadata.json"
METRICS_FILE = REPORTS_DIR / "metrics.json"
EXPERIMENTS_FILE = REPORTS_DIR / "experiments.json"

# --- Dataset -----------------------------------------------------------------
# DEPHIDES (MIT licence), "small_dataset". The address is pinned to one exact
# commit and each file is checked against a SHA-256 hash, so everyone who runs
# this project trains on identical data.
DATASET_NAME = "DEPHIDES (small_dataset)"
DATASET_LICENCE = "MIT"
DATASET_PAGE = "https://github.com/ebubekirbbr/dephides"
DATASET_PAPER = "https://doi.org/10.1109/ACCESS.2024.3352629"
DATASET_COMMIT = "e66ef86fc93c6881c194833d479db9862354d7c4"
DATASET_BASE_URL = (
    "https://raw.githubusercontent.com/ebubekirbbr/dephides/"
    f"{DATASET_COMMIT}/dataset/small_dataset"
)
DATASET_FILES = {
    "train.txt": "a7593fe02bebd6cfbce86475b1de967599d910337eaf2a49d9a8936050a8ce37",
    "val.txt": "01200730756213ec4a23a55e3032138a222054b8d5e6ed0b1105ea14e4824883",
    "test.txt": "b499772be0fa380273a959d750a7d7a0a346bd29a5f1ef1aac662eb2a6fe8af9",
}

# --- Reproducibility and splitting -------------------------------------------
RANDOM_STATE = 42
SAMPLE_SIZE = 150_000  # URLs kept after cleaning; use --full for all of them
TEST_FOLDS = 5  # 1 fold of 5 is held out, i.e. a 20% test set
CV_FOLDS = 5

# --- Modelling ---------------------------------------------------------------
# Extracted and displayed, but NOT given to the models, because the training data
# shows a gap that comes from how the URLs were collected, not from phishing:
#   has_https       67% of legitimate URLs against 2% of phishing URLs
#   num_subdomains  above 0 in 1.4% of legitimate URLs against 38% of phishing
# Real phishing sites routinely have HTTPS, and honest sites such as
# en.wikipedia.org have subdomains. src/experiments.py measures both choices.
EXCLUDED_FROM_MODEL = ("has_https", "num_subdomains")

# Security requirement used to choose each model's decision threshold: flag as
# many phishing URLs as possible while wrongly flagging at most this share of
# legitimate URLs (measured by cross-validation on training data only).
MAX_FALSE_POSITIVE_RATE = 0.05

LOG_FORMAT = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"


def setup_logging(level: int = logging.INFO) -> None:
    """Configure logging once for command-line entry points."""
    logging.basicConfig(level=level, format=LOG_FORMAT, datefmt="%H:%M:%S")
