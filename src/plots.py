"""Every chart of the project, in one dark style shared by reports and app."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")  # draw to files; no window needed

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure

from src import config

SURFACE, GRID, TEXT, MUTED = "#111c33", "#26344f", "#e8edf5", "#9fb0c9"
GREEN, BLUE, AMBER, RED = "#199e70", "#3987e5", "#c98500", "#e66767"

# A colour always means the same thing, in every chart (checked to be
# distinguishable with the common forms of colour blindness).
MODEL_COLOURS = {"logistic_regression": BLUE, "decision_tree": AMBER, "random_forest": GREEN}
MODEL_LABELS = {
    "logistic_regression": "Logistic Regression",
    "decision_tree": "Decision Tree",
    "random_forest": "Random Forest",
}
CLASS_NAMES = ["Legitimate", "Phishing"]

STYLE = {
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "grid.color": GRID, "grid.linewidth": 0.8,
    "text.color": TEXT, "axes.labelcolor": MUTED, "axes.titlecolor": TEXT,
    "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.titlesize": 13, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.titlepad": 14, "axes.spines.top": False, "axes.spines.right": False,
    "axes.axisbelow": True, "font.family": "DejaVu Sans", "font.size": 10,
    "legend.frameon": False,
}


plt.rcParams.update(STYLE)


def _figure(width: float, height: float, columns: int = 1):
    return plt.subplots(1, columns, figsize=(width, height), layout="constrained")


def save(figure: Figure, name: str) -> None:
    """Save a figure to reports/figures and free its memory."""
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    figure.savefig(config.FIGURES_DIR / f"{name}.png", dpi=150)
    plt.close(figure)


def readable(name: str) -> str:
    """'num_dots' -> 'Number of dots', 'has_ip_address' -> 'Has IP address'."""
    text = name.replace("num_", "number of ").replace("_", " ").replace("chars", "characters")
    for short in ("url", "ip", "https", "tld"):
        text = " ".join(short.upper() if word == short else word for word in text.split())
    return text[0].upper() + text[1:]


def class_distribution(labels: pd.Series) -> Figure:
    counts = labels.value_counts().sort_index()
    figure, axis = _figure(6, 3)
    bars = axis.barh(CLASS_NAMES, counts, color=[BLUE, RED], height=0.55)
    axis.bar_label(bars, [f"{n:,}  ({n / counts.sum():.0%})" for n in counts], padding=6, color=TEXT)
    axis.set(title="Training URLs per class", xlim=(0, counts.max() * 1.3), xticks=[])
    axis.spines[["bottom", "left"]].set_visible(False)
    axis.tick_params(length=0)
    return figure


def correlation_heatmap(features: pd.DataFrame) -> Figure:
    varying = features.loc[:, features.nunique() > 1]
    correlation = varying.rename(columns=readable).corr()
    diverging = LinearSegmentedColormap.from_list("div", [BLUE, "#33405a", RED])
    figure, axis = _figure(11, 9.5)
    sns.heatmap(
        correlation, mask=np.triu(np.ones_like(correlation, dtype=bool)), cmap=diverging,
        vmin=-1, vmax=1, square=True, linewidths=1, linecolor=SURFACE, ax=axis,
        cbar_kws={"shrink": 0.6, "label": "Pearson correlation"},
    )
    axis.set_title("Correlation between features (training data)")
    axis.tick_params(length=0)
    return figure


def model_comparison(metrics: dict[str, dict]) -> Figure:
    shown = {"accuracy": "Accuracy", "precision": "Precision", "recall": "Recall",
             "f1": "F1-score", "roc_auc": "ROC-AUC"}
    figure, axis = _figure(10, 4.4)
    width = 0.26
    for index, (name, values) in enumerate(metrics.items()):
        heights = [values[key] for key in shown]
        bars = axis.bar(np.arange(len(shown)) + (index - 1) * width, heights, width * 0.92,
                        color=MODEL_COLOURS[name], label=MODEL_LABELS[name])
        axis.bar_label(bars, fmt="%.2f", padding=2, fontsize=8, color=TEXT)
    axis.set_xticks(range(len(shown)), list(shown.values()))
    axis.set(title="Model comparison on unseen websites", ylim=(0, 1.08), yticks=np.arange(0, 1.1, 0.25))
    axis.grid(axis="y")
    axis.tick_params(length=0)
    axis.legend(ncols=3, loc="upper center", bbox_to_anchor=(0.5, -0.08), labelcolor=TEXT)
    return figure


def confusion_matrices(metrics: dict[str, dict]) -> Figure:
    figure, axes = _figure(12, 4.2, columns=len(metrics))
    ramp = LinearSegmentedColormap.from_list("seq", ["#16233f", GREEN])
    for axis, (name, values) in zip(np.atleast_1d(axes), metrics.items()):
        matrix = np.array(values["confusion_matrix"])
        share = matrix / matrix.sum(axis=1, keepdims=True)
        axis.imshow(share, cmap=ramp, vmin=0, vmax=1)
        for row in range(2):
            for column in range(2):
                axis.text(column, row, f"{matrix[row, column]:,}\n{share[row, column]:.1%}",
                          ha="center", va="center", color="white", fontsize=12)
        axis.set_xticks([0, 1], CLASS_NAMES)
        axis.set_yticks([0, 1], CLASS_NAMES, rotation=90, va="center")
        axis.set(title=MODEL_LABELS[name], xlabel="Predicted", ylabel="Actual")
        axis.tick_params(length=0)
        axis.spines[:].set_visible(False)
    return figure


def roc_curves(metrics: dict[str, dict]) -> Figure:
    figure, axis = _figure(6.6, 5.6)
    axis.plot([0, 1], [0, 1], linestyle="--", color=MUTED, linewidth=1, label="Random guessing")
    for name, values in metrics.items():
        axis.plot(values["roc_curve"]["fpr"], values["roc_curve"]["tpr"], linewidth=2,
                  color=MODEL_COLOURS[name],
                  label=f"{MODEL_LABELS[name]} (AUC {values['roc_auc']:.3f})")
        axis.plot(values["false_positive_rate"], values["recall"], "o", markersize=8,
                  color=MODEL_COLOURS[name], markeredgecolor=SURFACE, markeredgewidth=2)
    axis.set(title="ROC curves (dots: chosen thresholds)", xlabel="False positive rate",
             ylabel="Recall (true positive rate)", xlim=(-0.01, 1), ylim=(0, 1.01))
    axis.grid()
    axis.legend(loc="lower right", labelcolor=TEXT)
    return figure


def threshold_tradeoff(values: dict, name: str) -> Figure:
    curve = values["threshold_curve"]
    figure, axis = _figure(7.5, 4.2)
    axis.plot(curve["threshold"], curve["recall"], color=GREEN, linewidth=2, label="Recall (phishing caught)")
    axis.plot(curve["threshold"], curve["false_positive_rate"], color=RED, linewidth=2,
              label="False positive rate (false alarms)")
    axis.axvline(values["threshold"], color=TEXT, linestyle="--", linewidth=1)
    axis.annotate(f"chosen: {values['threshold']:.2f}", (values["threshold"], 1.02), xytext=(6, 0),
                  textcoords="offset points", color=TEXT)
    axis.set(title=f"Threshold trade-off: {MODEL_LABELS[name]}", xlabel="Decision threshold",
             ylabel="Share of URLs", xlim=(0, 1), ylim=(0, 1.1))
    axis.grid()
    axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncols=2, labelcolor=TEXT)
    return figure


def feature_importance(importance: dict[str, float], name: str, top: int = 15) -> Figure:
    """Bars for tree importances, or signed bars for logistic coefficients."""
    values = pd.Series(importance)
    values = values.reindex(values.abs().sort_values(ascending=False).index[:top])[::-1]
    signed = name == "logistic_regression"
    colours = [RED if v > 0 else BLUE for v in values] if signed else MODEL_COLOURS[name]
    figure, axis = _figure(8, 5.2)
    bars = axis.barh([readable(n) for n in values.index], values, color=colours, height=0.65)
    axis.bar_label(bars, fmt="%+.2f" if signed else "%.3f", padding=4, fontsize=8, color=TEXT)
    axis.margins(x=0.14)
    axis.set_title(f"{MODEL_LABELS[name]}: " + (
        "coefficients (red = towards phishing, blue = towards legitimate)" if signed
        else "feature importance"), fontsize=11)
    axis.set_xticks([])
    axis.spines[["bottom", "left"]].set_visible(False)
    axis.tick_params(length=0)
    return figure


def contributions(items: list[dict]) -> Figure:
    """Which features pushed ONE prediction towards phishing or legitimate."""
    items = items[::-1]
    values = [item["contribution"] for item in items]
    figure, axis = _figure(8, 0.42 * len(items) + 1.1)
    bars = axis.barh([f"{readable(i['feature'])} = {i['value']:.4g}" for i in items], values,
                     color=[RED if v > 0 else BLUE for v in values], height=0.62)
    axis.bar_label(bars, fmt="%+.3f", padding=4, fontsize=8, color=TEXT)
    axis.axvline(0, color=MUTED, linewidth=1)
    axis.margins(x=0.18)
    axis.set_title("Red pushes towards phishing, blue towards legitimate", fontsize=11)
    axis.set_xticks([])
    axis.spines[["bottom", "left"]].set_visible(False)
    axis.tick_params(length=0)
    return figure
