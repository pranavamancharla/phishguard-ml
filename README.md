# 🛡️ PHISHGUARD

**Intelligent URL threat detection and analysis, with honest evaluation.**

PHISHGUARD estimates whether a URL is likely to be phishing by looking only at its text. It compares three machine-learning models, explains every result, and runs as an interactive dashboard on your own computer. It never opens or shares the URLs you enter.

![Home dashboard](docs/screenshots/home.png)

## Problem statement

Phishing sites imitate trusted services to steal passwords and money. Block lists only contain sites that somebody has already reported. This project asks: **how much can be learned from the URL alone, before anyone visits it?**

## Features

- Extracts 32 characteristics from a URL, and safely handles malformed input
- Compares Logistic Regression, a Decision Tree and a Random Forest
- Selects a model by recall under a false-alarm limit, not by accuracy
- Explains each prediction exactly: baseline + contributions = model output
- Tests its own results: split by website, ablations, and a second dataset
- Has automated tests, including one proving that analysis uses no network

## Results

Measured on 30,000 URLs from websites that were **not** in the training data:

| Model | Recall | Precision | F1 | Accuracy | ROC-AUC | False alarms | Missed phishing |
|---|---|---|---|---|---|---|---|
| Logistic Regression | 0.809 | 0.925 | 0.863 | 0.885 | 0.956 | 5.3% | 2,558 |
| Decision Tree | 0.812 | 0.931 | 0.868 | 0.890 | 0.959 | 4.8% | 2,510 |
| **Random Forest** (selected) | **0.854** | 0.927 | **0.889** | **0.905** | **0.971** | 5.4% | **1,955** |

![ROC curves](reports/figures/roc_curves.png)

**How the model was selected.** Each model got the decision threshold that catches the most phishing while flagging at most 5% of legitimate URLs, measured by cross-validation on training data. The model with the highest recall won. The test set was not used for this.

**False negatives and false positives.** A missed phishing URL can cost someone a password. But if a tool flags too many honest sites, people ignore it. Lowering the threshold trades one mistake for the other:

![Threshold trade-off](reports/figures/threshold_tradeoff.png)

### Can these numbers be trusted?

`python -m src.experiments` checks the result in three ways (Random Forest, same threshold):

| Experiment | Recall | False alarms | ROC-AUC |
|---|---|---|---|
| Test set, split by website | 0.854 | 5.4% | 0.971 |
| Ordinary random split | 0.853 | 4.8% | 0.973 |
| **Different dataset** (Sahingoz et al., 2019) | 0.719 | 11.7% | 0.902 |
| Test set, if `has_https` were used | 0.914 | 5.4% | 0.985 |
| Different dataset, if `has_https` were used | 0.859 | 18.5% | 0.919 |
| Test set, if `num_subdomains` were used | 0.853 | 5.1% | 0.972 |
| Different dataset, if `num_subdomains` were used | 0.711 | 15.9% | 0.869 |

**Performance drops on a different dataset**, which is the more realistic estimate for new URLs.

**Why HTTPS is not used, although it improves the score.** In the training data, 67% of legitimate URLs use HTTPS against 2% of phishing URLs. That gap reflects when and how the URLs were collected, and phishing sites can easily get HTTPS today. The second dataset is of a similar age and has the same gap, so its better score is not evidence that the shortcut would work now. This is a reasoned decision, not one the metrics made.

**Why the subdomain count is not used.** Only 1.4% of legitimate training URLs have a subdomain against 38% of phishing URLs, so the model learned that `en.wikipedia.org` looks dangerous. Leaving the feature out costs almost nothing here and helps on the other dataset. Because that comparison supported the decision, the second dataset is not a fully independent test for this one choice.

## Architecture

```mermaid
flowchart LR
    A[Public dataset] --> B[Clean and<br/>remove duplicates]
    B --> C[Split by website]
    C -->|80%| D[Training set]
    C -->|20%| E[Test set]
    D --> F[Cross-validate,<br/>choose thresholds,<br/>train 3 models]
    F --> G[Saved models]
    E --> H[Evaluate once]
    G --> H
    H --> I[Reports and charts]
    U[URL typed by user] --> X[Extract features]
    X --> G
    G --> P[Prediction and<br/>explanation]
    P --> S[Streamlit app]
    I --> S
```

```
phishguard-ml/
├── app.py                      Streamlit dashboard
├── src/
│   ├── config.py               All paths and settings
│   ├── feature_extraction.py   URL text -> 32 numbers
│   ├── data_preprocessing.py   Download, clean, split, explore
│   ├── train.py                Pipelines, cross-validation, thresholds
│   ├── evaluate.py             Metrics and charts on the test set
│   ├── predict.py              Score one URL
│   ├── explain.py              Reasons for a prediction, importance
│   ├── experiments.py          Robustness checks
│   └── plots.py                Every chart
├── notebooks/exploratory_analysis.ipynb
├── tests/                      Unit tests
├── docs/LEARNING_GUIDE.md      The project explained step by step
├── data/  models/  reports/    Generated files, each with a README
└── requirements.txt
```

## Installation

You need Python 3.11 or newer.

```bash
cd phishguard-ml
python -m venv .venv

.venv\Scripts\activate           # Windows
source .venv/bin/activate        # macOS / Linux

pip install -r requirements.txt
```

## Usage

```bash
python -m src.data_preprocessing     # download and prepare data (47 MB, once)
python -m src.train                  # train the three models
python -m src.evaluate               # metrics and charts
python -m src.experiments            # optional robustness checks

streamlit run app.py                 # open the dashboard
python -m src.predict "example.com/login"    # or use the command line
python -m pytest                     # run the tests
```

Results are reproducible: the dataset is pinned and hash-checked, and all randomness uses one seed. Other library versions can change the last digits.

## Dataset

**DEPHIDES (small_dataset)**: Sahingoz, O. K., Buber, E., Kugu, E. (2024). *DEPHIDES: Deep Learning Based Phishing Detection System.* IEEE Access, 12, 8052–8070. [Paper](https://doi.org/10.1109/ACCESS.2024.3352629) · [Repository](https://github.com/ebubekirbbr/dephides) · MIT licence.

Its phishing URLs come from PhishTank and its legitimate URLs from Common Crawl. After cleaning, 518,508 URLs remain; a stratified sample of 150,000 is used by default. See [data/README.md](data/README.md) for details, and for why the popular UCI PhiUSIIL dataset was not chosen.

## Screenshots

| Scanner | Model performance |
|---|---|
| ![Scanner](docs/screenshots/scanner.png) | ![Performance](docs/screenshots/performance.png) |

![Feature analysis](docs/screenshots/features.png)

## Limitations

- **Not a replacement for browser protection.** A "potentially legitimate" result does not mean that a site is safe.
- Results fall on data from another source, as shown above.
- Honest sites with a subdomain are flagged far more often: 30% against 5% without one. `en.wikipedia.org` is a real example.
- Phishing is much rarer in daily life than in the test set. If 1 URL in 100 were phishing, only about 14% of warnings would be correct.
- The page behind the URL is not examined, and short links hide their destination.
- The data is several years old, and the word and domain lists are mostly English and hand-written.

## Future improvements

- Recent training data with more honest subdomains, and a test on newer URLs
- The Public Suffix List for exact domain splitting
- Similarity to well-known brand names, and domain age
- Probability calibration for realistic phishing rates

## Author

**[Your name]** · B.Tech CSE (AI & ML), [Your college]
[GitHub](https://github.com/your-username) · [LinkedIn](https://linkedin.com/in/your-profile) · [your.email@example.com]

Built with AI assistance as a learning project.
