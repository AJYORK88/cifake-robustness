"""Training curves: training loss and validation ROC-AUC per epoch, for each trained model.

Data: data.history("smallcnn"), data.history("smallcnn_aug") and, if present, data.history("resnet18").
Save: data.figure_path("training_curves.png") and return that path.
Caption in the report must state the split and the metric.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from src.figures import data

def extract_history(history, candidates: tuple[str, ...]) -> list[float] | None:
    """Extract the history of the first candidate that is present in the history."""
    if history is None:
        return None

    if isinstance(history, dict):
        for candidate in candidates:
            if candidate in history and history[candidate] is not None:
                values = [float(v) for v in history[candidate] if v is not None]
                if values:
                    return values

    elif isinstance(history, list) and history:
        for candidate in candidates:
            values = [float(row[candidate]) for row in history if isinstance(row, dict) and candidate in row and row[candidate] is not None]
            if values:
                return values
    return None

def make():
    #raise NotImplementedError("training_curves")
    data.apply_style()

    candidate_models = ("smallcnn", "smallcnn_aug", "resnet18")
    loaded: list[tuple[str, list[float], list[float]]] = []

    for model in candidate_models:
        try:
            hist = data.history(model)
        except Exception:
            hist = None

        train_loss = extract_history(hist, ("loss", "train_loss", "train_loss_epoch"))
        val_auc = extract_history(hist, ("val_roc_auc", "val_auc", "val_roc_auc_epoch", "auc"))

        if train_loss or val_auc:
            loaded.append((model, train_loss, val_auc or []))

    if not loaded:
        raise ValueError("No training history found for any of the candidate models.")

    fig, (ax_loss, ax_auc) = plt.subplots(1, 2, figsize=(10.5, 4.2), dpi=300)

    for idx, (model, train_loss, val_auc) in enumerate(loaded):
        label = getattr(data, "MODEL_LABELS", {}).get(model, model)
        color = getattr(data, "MODEL_COLORS", {}).get(model)

        if train_loss:
            epochs_loss = np.arange(1, len(train_loss) + 1)
            ax_loss.plot(
                epochs_loss,
                train_loss,
                marker="o",
                markersize=3.5,
                linewidth=1.8,
                label=label,
                color=color,
            )

        if val_auc:
            epochs_auc = np.arange(1, len(val_auc) + 1)
            ax_auc.plot(
                epochs_auc,
                val_auc,
                marker="o",
                markersize=3.5,
                linewidth=1.8,
                label=label,
                color=color,
            )

    ax_loss.set_title("Training Loss per Epoch")
    ax_loss.set_xlabel("Epoch")
    ax_loss.set_ylabel("Training Loss")
    ax_loss.grid(True, linestyle="--", alpha=0.4)
    ax_loss.legend(loc="best", fontsize=9)

    ax_auc.set_title("Validation ROC-AUC per Epoch")
    ax_auc.set_xlabel("Epoch")
    ax_auc.set_ylabel("Validation ROC-AUC")
    ax_auc.set_ylim(0.5, 1.02)
    ax_auc.grid(True, linestyle="--", alpha=0.4)
    ax_auc.legend(loc="best", fontsize=9)

    fig.tight_layout()
    out_path = data.figure_path("training_curves.png")
    fig.savefig(out_path)
    plt.close(fig)
    return out_path