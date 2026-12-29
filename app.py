"""PHISHGUARD dashboard.

Run:  streamlit run app.py

Everything shown is read from files produced by the training and evaluation
scripts; no result is typed into this file. Submitted URLs are analysed as text
on this computer. They are never opened, stored or sent anywhere.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from src import config, plots
from src.explain import shap_available, shap_contributions
from src.feature_extraction import FEATURE_DESCRIPTIONS, InvalidURLError, matched_patterns
from src.predict import ModelNotReadyError, Prediction, Predictor

st.set_page_config(page_title="PHISHGUARD", page_icon="🛡️", layout="wide")

STYLE = """
<style>
  .block-container {max-width: 1180px; padding-top: 3.5rem;}
  .brand {font-size: 2.6rem; font-weight: 800; letter-spacing: .06em; line-height: 1.1;}
  .brand span {color: #2ecc8f;}
  .tagline {color: #9fb0c9; font-size: 1.1rem; margin: .3rem 0 1.4rem;}
</style>
"""
RISK_ICONS = {"Low": "🟢", "Moderate": "🟡", "Elevated": "🟠", "High": "🔴"}


# --- Loading -----------------------------------------------------------------
@st.cache_resource(show_spinner="Loading models ...")
def load_predictor() -> Predictor:
    return Predictor()


@st.cache_data
def read_json(path: Path, modified: float) -> dict:
    """``modified`` is part of the cache key, so an updated file is re-read."""
    return json.loads(path.read_text(encoding="utf-8"))


def load_report(path: Path) -> dict | None:
    return read_json(path, path.stat().st_mtime) if path.exists() else None


def show(figure) -> None:
    st.pyplot(figure)
    plt.close(figure)


def need(report: dict | None, command: str) -> dict:
    """Stop the page with instructions if a report has not been created yet."""
    if report is None:
        st.warning(f"This page needs results that do not exist yet. Run `{command}`.")
        st.stop()
    return report


# --- Pages -------------------------------------------------------------------
def home_page() -> None:
    st.markdown('<div class="brand">🛡️ PHISH<span>GUARD</span></div>'
                '<div class="tagline">Intelligent URL threat detection and analysis</div>',
                unsafe_allow_html=True)
    st.write("PHISHGUARD reads the text of a web address, measures its characteristics and "
             "estimates whether it resembles known phishing URLs. It never opens the address.")

    metrics = need(load_report(config.METRICS_FILE), "python -m src.evaluate")
    dataset = need(load_report(config.DATASET_SUMMARY_FILE), "python -m src.data_preprocessing")
    selected = metrics["selected_model"]
    best = metrics["models"][selected]

    columns = st.columns([1, 1.5, 1, 1])
    columns[0].metric("Models trained", len(metrics["models"]), border=True)
    columns[1].metric("Selected model", plots.MODEL_LABELS[selected], border=True)
    columns[2].metric("URLs used", f"{dataset['used_rows']:,}", border=True)
    columns[3].metric("Features used", len(best["importance"]), border=True)

    st.subheader("Results on unseen websites")
    columns = st.columns(4)
    columns[0].metric("Phishing caught (recall)", f"{best['recall']:.1%}", border=True)
    columns[1].metric("False alarms", f"{best['false_positive_rate']:.1%}", border=True,
                      help="Share of legitimate URLs that were wrongly flagged")
    columns[2].metric("F1-score", f"{best['f1']:.3f}", border=True)
    columns[3].metric("ROC-AUC", f"{best['roc_auc']:.3f}", border=True)
    st.caption(f"Selected by: {metrics['selection_rule']}. "
               f"{best['false_negatives']:,} of {dataset['test']['phishing']:,} phishing URLs in "
               "the test set were missed.")

    left, right = st.columns([3, 2])
    with left:
        show(plots.model_comparison(metrics["models"]))
    with right, st.container(border=True):
        st.markdown("**Dataset**")
        st.markdown(
            f"- [{dataset['name']}]({dataset['page']}), {dataset['licence']} licence\n"
            f"- {dataset['cleaning']['clean_rows']:,} URLs after cleaning, "
            f"{dataset['used_rows']:,} sampled\n"
            f"- Training: {dataset['train']['rows']:,} URLs, "
            f"{dataset['train']['phishing'] / dataset['train']['rows']:.0%} phishing\n"
            f"- Test: {dataset['test']['rows']:,} URLs from websites not in training"
        )


def show_verdict(result: Prediction) -> None:
    with st.container(border=True):
        st.code(result.url, language=None, wrap_lines=True)
        message = f"**{result.label}**"
        if result.is_phishing:
            st.error(message, icon="⚠️")
        else:
            st.success(message, icon="🔎")
        columns = st.columns(3)
        columns[0].metric("Estimated phishing probability", result.probability_text)
        columns[1].metric("Risk level", f"{RISK_ICONS[result.risk_level]} {result.risk_level}")
        columns[2].metric("Flagged from", f"{result.threshold:.0%}",
                          help="Decision threshold chosen on training data")
        st.caption("This is a statistical estimate based only on the text of the URL. It is not a "
                   "guarantee that a website is safe or malicious.")
    if result.is_phishing and result.features["num_subdomains"] > 0:
        st.info("This address has a subdomain. The model raises more false alarms on such "
                "addresses, even honest ones like en.wikipedia.org, because its training data "
                "contains few legitimate examples. See **About project**.", icon="ℹ️")


def show_contributions(result: Prediction, top: int = 8) -> None:
    show(plots.contributions(result.explanation["contributions"][:top]))
    unit = result.explanation["unit"]
    st.caption(f"Contributions in {unit}, starting from a baseline of "
               f"{result.explanation['baseline']:.3f}. They describe how the model reached its "
               "output, not what causes a site to be phishing.")


def scanner_page() -> None:
    st.title("URL scanner")
    predictor = load_predictor()
    names = predictor.model_names
    with st.form("scan"):
        url = st.text_input("URL to analyse", placeholder="example.com/login", max_chars=10_000)
        model_name = st.selectbox("Model", names, index=names.index(predictor.selected_model),
                                  format_func=plots.MODEL_LABELS.get)
        submitted = st.form_submit_button("Analyse URL", type="primary")
    if submitted:
        st.session_state.pop("result", None)
        try:
            st.session_state["result"] = predictor.predict(url, model_name)
        except InvalidURLError as error:
            st.warning(str(error))

    result: Prediction | None = st.session_state.get("result")
    if result is None:
        st.caption("The address is analysed as text on this computer. It is never opened or shared.")
        return
    show_verdict(result)

    left, right = st.columns([3, 2])
    with left:
        st.subheader("What influenced the result")
        show_contributions(result)
    with right:
        st.subheader("Notable characteristics")
        for pattern in matched_patterns(result.url):
            st.markdown(f"- Suspicious pattern: {pattern}")
        keys = ["has_ip_address", "is_shortened", "has_at_symbol", "has_suspicious_port",
                "has_punycode", "has_suspicious_tld", "has_long_hostname", "has_hex_string",
                "suspicious_word_in_host"]
        found = [name for name in keys if result.features[name]]
        for name in found:
            st.markdown(f"- {FEATURE_DESCRIPTIONS[name]}")
        if not found and not matched_patterns(result.url):
            st.markdown("- None of the usual warning signs were found.")
        st.markdown(f"- HTTPS: {'yes' if result.features['has_https'] else 'no or not given'}. "
                    "HTTPS encrypts the connection; it does not show that a site is honest.")


def performance_page() -> None:
    st.title("Model performance")
    report = need(load_report(config.METRICS_FILE), "python -m src.evaluate")
    models = report["models"]
    st.write(f"Measured on {report['test_rows']:,} URLs from websites that were not used for training.")
    table = pd.DataFrame({
        plots.MODEL_LABELS[name]: {
            "Accuracy": v["accuracy"], "Precision": v["precision"], "Recall": v["recall"],
            "F1-score": v["f1"], "ROC-AUC": v["roc_auc"], "False positive rate": v["false_positive_rate"],
            "Missed phishing URLs": v["false_negatives"], "False alarms": v["false_positives"],
        } for name, v in models.items()
    }).T
    st.dataframe(table.style.format("{:.3f}").format("{:,.0f}", subset=["Missed phishing URLs", "False alarms"]))

    show(plots.model_comparison(models))
    show(plots.confusion_matrices(models))
    left, right = st.columns(2)
    with left:
        show(plots.roc_curves(models))
    with right:
        name = st.selectbox("Threshold trade-off for", list(models),
                            index=list(models).index(report["selected_model"]),
                            format_func=plots.MODEL_LABELS.get)
        show(plots.threshold_tradeoff(models[name], name))

    best = models[report["selected_model"]]
    st.subheader("Two kinds of mistakes")
    st.markdown(
        f"- **False negative:** a phishing URL is missed. A user may lose a password or money. "
        f"The selected model missed {best['false_negatives']:,}.\n"
        f"- **False positive:** an honest URL is flagged. Too many of these and people stop "
        f"listening to the warnings. The selected model raised {best['false_positives']:,}.\n"
        f"- Lowering the threshold catches more phishing but raises more false alarms. All models "
        f"were limited to {config.MAX_FALSE_POSITIVE_RATE:.0%} false alarms on training data, then "
        f"compared by recall.\n"
        f"- Phishing is far rarer in daily life than in this test set. If only 1 URL in 100 were "
        f"phishing, about {best['precision_if_1pct_phishing']:.0%} of warnings would be correct."
    )


def features_page() -> None:
    st.title("Feature analysis")
    report = need(load_report(config.METRICS_FILE), "python -m src.evaluate")
    st.subheader("Overall importance")
    names = list(report["models"])
    name = st.segmented_control("Model", names, default=report["selected_model"],
                                format_func=plots.MODEL_LABELS.get) or report["selected_model"]
    show(plots.feature_importance(report["models"][name]["importance"], name))
    st.info("Importance shows what a model relies on across all URLs. It is not necessarily a "
            "causal explanation of an individual prediction, and related features share "
            "importance between them.", icon="ℹ️")

    st.subheader("Your last scanned URL")
    result: Prediction | None = st.session_state.get("result")
    if result is None:
        st.write("Analyse a URL in the scanner to see its features here.")
        return
    st.code(result.url, language=None, wrap_lines=True)
    st.caption(f"Model: {plots.MODEL_LABELS[result.model_name]}")
    show_contributions(result, top=12)
    if result.model_name != "logistic_regression" and shap_available():
        if st.toggle("Show SHAP values"):
            predictor = load_predictor()
            row = pd.DataFrame([result.features])[predictor.metadata["features"]]
            show(plots.contributions(shap_contributions(predictor.model(result.model_name), row)[:12]))

    medians = need(load_report(config.DATASET_SUMMARY_FILE),
                   "python -m src.data_preprocessing")["train_feature_medians"]
    st.markdown("**All extracted features**")
    st.dataframe(pd.DataFrame({
        "Characteristic": FEATURE_DESCRIPTIONS,
        "This URL": result.features,
        "Typical legitimate": medians["legitimate"],
        "Typical phishing": medians["phishing"],
    }).round(3), hide_index=True, column_config={"Characteristic": st.column_config.TextColumn(width="large")})
    st.caption("'Typical' is the median of the training URLs. For yes/no features, 1 means yes.")


def about_page() -> None:
    st.title("About project")
    dataset = need(load_report(config.DATASET_SUMMARY_FILE), "python -m src.data_preprocessing")
    experiments = load_report(config.EXPERIMENTS_FILE)
    st.markdown(f"""
**Objective.** Learn to recognise phishing from the text of a URL, evaluate it honestly, and explain
each result. This is an educational, defensive security project.

**Technologies.** Python, Pandas, NumPy, Scikit-learn, Matplotlib, Seaborn, Streamlit, Joblib, Pytest.

**Algorithms.** Logistic Regression (a weighted sum), Decision Tree (a chain of yes/no questions) and
Random Forest (the average of many different trees).

**Dataset.** [{dataset['name']}]({dataset['page']}), published with
[a peer-reviewed paper]({dataset['paper']}) under the {dataset['licence']} licence.
""")
    st.subheader("Limitations")
    limits = [
        "Only the text of the URL is analysed, never the page behind it. A shortened link hides "
        "its real destination.",
        f"HTTPS is not used by the models. In the training data "
        f"{dataset['train_https_share']['legitimate']:.0%} of legitimate URLs use it against "
        f"{dataset['train_https_share']['phishing']:.0%} of phishing URLs, which reflects how the "
        "data was collected rather than today's web.",
        "The data is several years old. Attackers change their methods, so results on new "
        "phishing URLs will probably be lower.",
    ]
    if experiments:
        outside = experiments["ablation"]["submitted model"]["external_dataset"]
        inside = experiments["external"]["same_dataset"]
        limits += [
            f"On a different dataset ({experiments['external']['name']}) recall falls to "
            f"{outside['recall']:.0%} and false alarms rise to {outside['false_positive_rate']:.0%}.",
            f"Legitimate addresses with a subdomain are flagged "
            f"{inside['false_positive_rate_with_subdomain']:.0%} of the time, against "
            f"{inside['false_positive_rate_without_subdomain']:.0%} without one.",
        ]
    st.markdown("\n".join(f"- {text}" for text in limits))
    st.subheader("Future improvements")
    st.markdown("- Train on recent data that includes more honest subdomains\n"
                "- Use the Public Suffix List to separate domains exactly\n"
                "- Add features such as domain age and similarity to well-known brand names\n"
                "- Test on URLs newer than the training data")


def main() -> None:
    st.markdown(STYLE, unsafe_allow_html=True)
    page = st.navigation([
        st.Page(home_page, title="Home", icon="🏠", default=True),
        st.Page(scanner_page, title="URL scanner", icon="🔍", url_path="scanner"),
        st.Page(performance_page, title="Model performance", icon="📊", url_path="performance"),
        st.Page(features_page, title="Feature analysis", icon="🧬", url_path="features"),
        st.Page(about_page, title="About project", icon="📘", url_path="about"),
    ])
    try:
        page.run()
    except ModelNotReadyError as error:
        st.error(str(error))


main()
