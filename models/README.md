# Models

Created by `python -m src.train` and ignored by Git, because they can be rebuilt.

| File | Content |
|---|---|
| `logistic_regression.joblib`, `decision_tree.joblib`, `random_forest.joblib` | Complete pipelines: preprocessing and model |
| `metadata.json` | Thresholds, cross-validation results, selected model, library versions |

- Saved models only load with the **same scikit-learn version**. If yours differs, the app asks you to retrain.
- A `.joblib` file can run code when it is loaded. Only load files you made yourself or got from a source you trust.
