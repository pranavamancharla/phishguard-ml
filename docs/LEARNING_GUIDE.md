# Learning guide

Work through one stage at a time. Run the command, read the file, answer the questions, and only then move on. The full code is in the files named in each stage.

| Stage | Topic | File |
|---|---|---|
| 0 | Setup and overall picture | `config.py` |
| 1 | URL → numbers | `feature_extraction.py` |
| 2 | Data | `data_preprocessing.py` |
| 3 | Training | `train.py` |
| 4 | Evaluation | `evaluate.py` |
| 5 | Prediction and explanation | `predict.py`, `explain.py` |
| 6 | Doubting your own results | `experiments.py` |
| 7 | The app | `app.py`, `plots.py` |
| 8 | Tests and GitHub | `tests/` |

---

## Stage 0: Setup

**What and why.** A *virtual environment* is a private folder of libraries for one project, so projects cannot break each other.

**Run**

```bash
python --version          # must be 3.11 or newer
python -m venv .venv
.venv\Scripts\activate    # Windows   (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
python -m pytest          # all tests should pass
```

**The big picture.** A model cannot read a URL. So we (1) turn URLs into numbers, (2) show the model thousands of labelled examples, (3) test it on URLs it has never seen, and (4) use it on new ones.

**Python concepts.** In `config.py`, `Path(__file__).resolve().parent.parent` finds the project folder on any computer. That is why no path is hardcoded.

**Common errors**

| Error | Fix |
|---|---|
| `running scripts is disabled` (PowerShell) | Use Command Prompt instead, and run `.venv\Scripts\activate.bat` |
| `No module named 'src'` | Run from the `phishguard-ml` folder, as `python -m src.train`, not `python src/train.py` |
| `No module named 'sklearn'` | The environment is not active. Look for `(.venv)` at the start of the line |

---

## Stage 1: Feature extraction

**What it does.** Turns one URL into 32 numbers, called *features*.

**Why.** Models do arithmetic. "Has 4 dots" can be calculated with; "looks strange" cannot.

**Run**

```bash
python -m src.feature_extraction "http://paypal.com.secure-login.example.tk/verify.php"
```

**Python concepts**

- `urlsplit` cuts a URL into scheme, host, path and query.
- *Regular expressions* describe text patterns: `%[0-9a-f]{2}` means a percent sign followed by two hexadecimal characters.
- `@dataclass` creates a small class for holding data.
- `try / except ValueError` handles malformed URLs instead of crashing.

**ML concepts**

- *Feature engineering*: using knowledge of the problem to choose useful numbers. In `paypal.com.example.tk` the real site is `example.tk`, so we look for `.com` inside a hostname.
- *Entropy* measures randomness. `google` is low, `x7f9q2kd` is high.
- *Normalisation*: `http://`, `https://` and `www.` are removed before measuring, so the model cannot use them to recognise how a URL was collected.

**Common errors.** `InvalidURLError` is intended: the input has no usable web address.

**Check yourself**

1. Which site does `http://google.com@evil.example/` really open?
2. Why is HTTPS not proof that a site is honest?

<details><summary>Answers</summary>

1. `evil.example`. Everything before `@` is treated as a user name.
2. HTTPS encrypts the connection to a site. It says nothing about who runs it, and certificates are free.
</details>

---

## Stage 2: Data

**What it does.** Downloads the dataset, cleans it, splits it and draws charts.

**Why.** Errors in the data become errors in the model, and no algorithm repairs them.

**Run**

```bash
python -m src.data_preprocessing
```

Then open `reports/figures/`, or the notebook (`pip install -r requirements-optional.txt`, then `jupyter notebook`).

**Python concepts.** A Pandas *DataFrame* is a table. `groupby` splits it into groups, `drop_duplicates` removes repeats, and `data[condition]` keeps the matching rows.

**ML concepts**

- *Label encoding*: legitimate → 0, phishing → 1.
- *Train/test split*: like practice questions and the exam. Testing on training data only measures memory.
- *Stratified*: both parts keep the same share of phishing.
- *Data leakage*: information from the test set reaches training. If pages of one phishing site were in both sets, the model could just recognise the site. `StratifiedGroupKFold` keeps each website on one side.
- *Correlation*: from −1 to 1, how strongly two features move together.

**Common errors**

| Error | Fix |
|---|---|
| `Could not download` | Check your connection. College networks may block it, so try a mobile hotspot |
| Antivirus warning | The files list real phishing addresses as text. Never open those addresses |

**Check yourself:** if 95% of URLs were legitimate, how accurate is a model that always answers "legitimate"?

<details><summary>Answer</summary>
95%, although it catches no phishing at all. That is why accuracy alone is not enough.
</details>

---

## Stage 3: Training

**What it does.** Trains three models, picks a threshold for each, and selects one.

**Run**

```bash
python -m src.train
```

**The models**

- **Logistic Regression** multiplies each feature by a learned weight, adds everything up, and squeezes the sum to 0–1 with the *sigmoid* function. Simple and easy to explain.
- **Decision Tree** asks yes/no questions such as "more than 2 dots?". Left unlimited it memorises its training data (*overfitting*), so depth and leaf size are restricted.
- **Random Forest** averages 150 trees, each built from different random rows and features. Their individual mistakes partly cancel out.

**Python and ML concepts**

- A `Pipeline` joins preprocessing and model. During cross-validation the scaler is then fitted only on the training folds, which prevents leakage.
- `StandardScaler` gives features the same scale. Logistic Regression needs it. Trees do not, since they compare one feature with one cut-off at a time.
- `log1p` compresses extreme values, such as a URL with 6,000 characters.
- *Cross-validation*: split the training data into 5 parts, train on 4, predict the fifth, and rotate. Every training URL gets a fair prediction without touching the test set.
- *Threshold*: the probability from which we say "phishing". 0.5 is only a habit. We choose the threshold that catches the most phishing with at most 5% false alarms.

**Common errors.** `train.csv not found`: do stage 2 first. `MemoryError`: close other programs, or lower `SAMPLE_SIZE` in `config.py`.

**Experiment:** remove `max_depth` and `min_samples_leaf` from the Decision Tree and retrain. What happens to its cross-validated recall, and why?

---

## Stage 4: Evaluation

**What it does.** Measures the saved models once on the test set.

**Run**

```bash
python -m src.evaluate
```

The Random Forest's *confusion matrix*:

| | Predicted legitimate | Predicted phishing |
|---|---|---|
| **Really legitimate** | 15,740 | 902 (false positives) |
| **Really phishing** | 1,955 (false negatives) | 11,403 |

Work these out with a calculator, then compare with `reports/metrics.json`:

- **Recall** = 11,403 / (11,403 + 1,955) = 0.854. Of all phishing, how much did we catch?
- **Precision** = 11,403 / (11,403 + 902) = 0.927. Of all warnings, how many were right?
- **F1** = 2 × precision × recall / (precision + recall) = 0.889. One number that is high only if both are.
- **Accuracy** = (15,740 + 11,403) / 30,000 = 0.905.
- **ROC-AUC** = 0.971. The chance that a random phishing URL scores higher than a random legitimate one. It does not depend on the threshold.

**The base-rate trap.** Take 10,000 URLs of which 100 are phishing. We catch about 85, but also flag 5.4% of the 9,900 honest ones, about 537. Only 85 of 622 warnings are right: 14%. The model is the same; phishing is just rarer than in the test set.

**Common errors.** `The models were saved with scikit-learn ...`: your version differs, so run stages 2 and 3.

---

## Stage 5: Prediction and explanation

**Run**

```bash
python -m src.predict "http://192.168.10.5/bank/login.php"
python -m src.predict "http://192.168.10.5/bank/login.php" --model logistic_regression
```

**How the explanations work**

- *Logistic Regression*: weight × scaled value. Positive pushes towards phishing, negative towards legitimate. The unit is *log-odds*.
- *Trees*: follow the URL from the root to its leaf. If "more than 2 dots" raises the phishing share from 45% to 70%, dots receive +0.25. A forest averages this over all its trees.

Baseline + all contributions = the model's output. A unit test checks this.

**Importance is not cause.** Dots do not cause phishing. The model found that they often appear together in this dataset. Related features, such as hostname length and dots, also share importance.

**SHAP** (optional) divides credit more fairly between related features. After `pip install shap`, a switch appears on the Feature analysis page once you have scanned a URL with a tree-based model.

**Python concepts.** `joblib` saves a trained model to disk. The app loads it once and reuses it.

---

## Stage 6: Doubting your own results

This is the most valuable stage, and a strong topic for interviews.

**Run**

```bash
python -m src.experiments
```

1. **Random split or split by website?** The scores were nearly equal here, because few websites repeat in this dataset. We could only know that by measuring.
2. **Shortcuts (ablation).** An *ablation* adds or removes one part to see its effect. With HTTPS as a feature, recall rises from 0.854 to 0.914. We still leave it out, because the gap comes from how the data was collected. A better score is not always a better model.
3. **Another dataset.** Recall falls from 0.854 to 0.719. This is *distribution shift*: other URLs, other habits.

**Check yourself:** why is `en.wikipedia.org` flagged?

<details><summary>Answer</summary>
Only 1.4% of the legitimate training URLs have a subdomain. The subdomain count is not given to the model, but the number of dots and the hostname length still carry some of the same information. The real solution is better training data.
</details>

---

## Stage 7: The app

**Run**

```bash
streamlit run app.py
```

Your browser opens `http://localhost:8501`. Press Ctrl+C in the terminal to stop.

**Python concepts**

- Streamlit runs the whole file again after every click. `st.session_state` remembers values in between.
- `@st.cache_resource` is a *decorator*: it adds behaviour to a function, here "run once and keep the result".

**Common errors.** `Port 8501 is already in use`: add `--server.port 8502`. `streamlit: command not found`: use `python -m streamlit run app.py`.

---

## Stage 8: Tests and GitHub

`python -m pytest` runs small checks: does an IP address give `has_ip_address = 1`? Do contributions add up? When you change the code, the tests tell you what broke.

First replace the author placeholders in `README.md`. Then create an **empty** repository on GitHub and run:

```bash
git init
git add .
git status        # data/ and models/ must list only their README.md
git commit -m "PHISHGUARD: phishing URL detection"
git branch -M main
git remote add origin https://github.com/YOUR-USERNAME/phishguard-ml.git
git push -u origin main
```

---

## Interview questions

Answer aloud in your own words before you read the hints.

1. **Why did you choose Random Forest?** All models had the same 5% false-alarm limit; it had the highest cross-validated recall.
2. **Why not choose by accuracy?** It treats both mistakes as equal, and it misleads when one class is rare.
3. **How did you prevent leakage?** Pipelines, split by website, thresholds from training data, test set used only for the final evaluation.
4. **Why did you drop a feature that improved the score?** Stage 6.
5. **How would it do in the real world?** Worse. Quote the second dataset and the base-rate trap.
6. **How could an attacker avoid it?** With a short, clean domain, no suspicious words, or a hacked honest site.
7. **What would you do next?** Newer data, brand similarity, domain age, calibration.
8. **What did you build yourself?** Be honest about AI assistance, then show what you understand and what you changed. The exercises here and in the notebook are a good way to make the project your own.
