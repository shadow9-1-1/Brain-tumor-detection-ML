"""Draw confusion matrices and one-vs-rest ROC curves for the held-out test set."""

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from dataset import LABELS
from features import CACHE
from train import RESULTS

NAMES = {"svm": "SVM", "knn": "KNN", "logistic": "Logistic regression"}
CLASSES = ["Glioma", "Meningioma", "No tumor", "Pituitary"]
INK = "#172e43"
MUTED = "#415770"
COLORS = ["#2364b3", "#d05716", "#098070", "#8850ab"]


def main():
    reports = {key: json.loads((RESULTS / f"{key}.json").read_text()) for key in NAMES}
    count = sum(reports["svm"]["split_counts"]["test"].values())
    plt.rcParams.update({"text.color": INK, "axes.labelcolor": MUTED,
                         "xtick.color": MUTED, "ytick.color": MUTED})
    fig, axes = plt.subplots(2, 3, figsize=(13, 9))
    fig.subplots_adjust(left=.10, right=.98, top=.83, bottom=.09, wspace=.26, hspace=.45)
    fig.text(.042, .94, "Brain MRI classification", weight="bold", fontsize=22)
    fig.text(.042, .898, f"Same {count:,} test images for all models. Rows show actual classes "
             "and columns show predictions. Shading shows the share of each row.", color=MUTED, fontsize=11)
    cmap = LinearSegmentedColormap.from_list("teal", ["#eef5f7", "#6eb9b2", "#095764"])
    for column, (key, name) in enumerate(NAMES.items()):
        report = reports[key]
        assert tuple(report["labels"]) == LABELS
        ax = axes[0, column]
        counts = np.array(report["confusion_matrix"])
        shares = counts / counts.sum(axis=1, keepdims=True)
        ax.imshow(shares, cmap=cmap, vmin=0, vmax=1, aspect="auto")
        ax.set_title(f"{name}   {report['test']['accuracy']:.2%}", weight="bold", pad=12, fontsize=13)
        for (i, j), value in np.ndenumerate(counts):
            ax.text(j, i, str(value), ha="center", va="center", fontsize=13,
                    color="white" if shares[i, j] > .68 else INK, weight="bold" if i == j else "normal")
        ax.set_yticks(range(4), CLASSES if column == 0 else [])
        ax.set_xticks(range(4), CLASSES, fontsize=9)
        ax.tick_params(length=0, pad=7)
        ax.spines[:].set_visible(False)

        ax = axes[1, column]
        curves = json.loads((CACHE.parent / f"{key}_roc.json").read_text())
        ax.set_title(f"Macro AUC   {report['test']['auc']:.4f}", weight="bold", pad=10)
        ax.plot([0, 1], [0, 1], color="#a9b9c1", ls="--", lw=1)
        for label, title, color in zip(LABELS, CLASSES, COLORS):
            curve = curves[label]
            auc = report["per_class"][label]["auc"]
            ax.plot(curve["fpr"], curve["tpr"], color=color, lw=1.8, label=f"{title}   {auc:.3f}")
        ax.legend(frameon=False, loc="lower right", fontsize=9)
        ax.set(xlim=(-.012, 1), ylim=(0, 1.015), xlabel="False positive rate")
        if column == 0:
            ax.set_ylabel("True positive rate")
        ax.spines[:].set_visible(False)
        ax.grid(color="#e1e8ea", linewidth=.7)
        ax.set_axisbelow(True)
    fig.savefig(RESULTS / "comparison.png", dpi=145)
    plt.close(fig)


if __name__ == "__main__":
    main()
