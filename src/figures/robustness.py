"""Main result: test-set ROC-AUC under each test-time corruption, for each model (make(split="val") gives the
validation version).

Data: data.eval_metrics(model, corrupt)["roc_auc"] for model in data.MODELS (skip any not yet run) and corrupt in data.CONDITIONS.
Save: data.figure_path("robustness.png") and return that path.
Caption in the report must state the split and the metric.
"""

#To make graph
#python -m src.figures robustness

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from src.figures import data


def make(split: str = "test") -> None:
    """Make the robustness figure for the given split (val or test)."""
    data.apply_style()
    #raise NotImplementedError("robustness")

    models = data.MODELS
    conditions = data.CONDITIONS

    x = np.arange(len(conditions))
    width = 0.19

    fig, ax = plt.subplots(figsize=(9.2, 4.8))

#changed this to add other things to the graph other than baseline
    for idx, model in enumerate(models):
        scores = []
        for condition in conditions:
            try:
                metrics = data.eval_metrics(model, condition, split=split)
                score = metrics["roc_auc"] if metrics and "roc_auc" in metrics else None
            except Exception:
                score = None

            scores.append(np.nan if score is None else float(score))

        if all(np.isnan(scores)):
            continue 


        offset = (idx -(len(models) - 1) / 2) * width
        bars = ax.bar(x + offset, scores, width, label=data.MODEL_LABELS[model], color=data.MODEL_COLORS[model])

#added if statement to add the score on top of each bar, but only if the score is not NaN
        for bar, score in zip(bars, scores):
            if not np.isnan(score):
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{score:.3f}", ha="center", va="bottom", fontsize=8)


    split_name = data.split_label(split)
    ax.set_title(f"Test ROC-AUC Under Each Corruption")
    ax.set_ylabel("ROC-AUC")
    ax.set_xticks(x)
    ax.set_xticklabels([data.CONDITION_LABELS[condition] for condition in conditions])
    ax.set_ylim(0.5, 1.08)
    ax.grid(axis="y", linestyle="--", alpha=0.7)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), fontsize=10, ncols=4)

    #fig.text(0.1, 0.1, f"Data Split: {split_name}, Metric: ROC-AUC", fontsize=10, color="#444444")

    fig.tight_layout()  # Adjust layout to make room for the caption
    out_path = data.figure_path("robustness.png")
    fig.savefig(out_path)
    plt.close(fig)
    return out_path