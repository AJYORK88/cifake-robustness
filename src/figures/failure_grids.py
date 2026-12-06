"""Qualitative analysis: validation fakes that SmallCNN catches when clean but misses when blurred. Each column shows
one image clean (top) and blurred (bottom), with SmallCNN's P(FAKE) and, on the blurred image, the augmented model's P(FAKE).

Data: the "broken_by_corruption" images saved by src.gradcam (data.gradcam("blur", "fake")). Only if those Grad-CAM
results are missing does it fall back to data.failure_cases("smallcnn", "blur") and data.failure_cases("smallcnn_aug", "blur").
Save: data.figure_path("failure_grids.png") and return that path.
Caption in the report must state the split and the metric.
"""
#To make graph
#python -m src.figures failure_grids

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from src.figures import data

#added find_model to find the matching model in the data.MODELS list, since the model names in the failure_cases payload may not match exactly
def find_model(models_arr, target: tuple[str, ...], fallback_idx: int) -> int:
    """Find the index of the model in models_arr that matches the target tuple, or return fallback_idx if not found."""
    if models_arr is None:
        return fallback_idx
    for idx, model in enumerate(models_arr):
        if tuple(str(model).lower().split("_")) == target:
            return idx
    return fallback_idx

#sample count and group label checkers
def _select_items(gc: dict, max_per_group: int) -> list[int]:
    """Select up to max_per_group items from each group in the Grad-CAM data."""
    n_per_group = len(gc["images"])
    if "groups" in gc:
        groups = [str(g).lower() for g in np.array(gc["groups"]).tolist()]
        broken_by_corruption = [i for i, g in enumerate(groups) if "broken_by_corruption" in g or ("blur" in g and "miss" in g)]
        if broken_by_corruption:
            return broken_by_corruption[:max_per_group]
    return list(range(min(n_per_group, max_per_group)))
#if this doesn't work swap n_per_group and max_per_group in the return statement, but I think this is correct

def _collect_items(payload: dict, limit: int = 6) -> list[dict]:
    """Extract up to `limit` image records from a failure_cases JSON payload."""
    if not isinstance(payload, dict):
        return []

    groups = payload.get("groups")
    if isinstance(groups, dict) and groups:
        # Prioritize fake/blur/miss groups first (clean hit -> blur miss fakes)
        priority = [
            k for k in groups
            if any(w in k.lower() for w in ("broken", "fake", "blur", "miss", "flip"))
        ]
        ordered = priority + [k for k in groups if k not in priority]

        out: list[dict] = []
        for k in ordered:
            for row in groups.get(k) or []:
                if isinstance(row, dict) and row.get("path"):
                    out.append(row)
                    if len(out) >= limit:
                        return out
        if out:
            return out

    for list_key in ("cases", "items", "examples", "samples"):
        rows = payload.get(list_key)
        if isinstance(rows, list):
            return [r for r in rows if isinstance(r, dict) and r.get("path")][:limit]

    return []


def _cell_label(item: dict) -> float | None:
    """Format short ground-truth / score text above each image tile."""
    for k in ("prob_fake", "fake_prob", "p_fake", "score", "prob", "y_score"):
        if isinstance(item.get(k), (int, float)):
            return float(item.get(k))
    return None



def make(split: str = "val", max_per_row: int = 6):
    """Build qualitative blur failure grid comparing smallcnn and smallcnn_aug."""
    data.apply_style()

    gc = data.gradcam("blur", "fake")

    split_name = "Validation" if split == "val" else "Test"

    if "images" in gc and "p_fake" in gc:
        images = np.array(gc["images"])
        p_fake = np.array(gc["p_fake"])

        items = _select_items(gc, max_per_row)
        col = max(len(items), 1)

        models_arr = gc["models"] if "models" in gc else None
        base_model_idx = find_model(models_arr, ("smallcnn",), 0)
        aug_model_idx = find_model(models_arr, ("aug",), min(1, p_fake.shape[0] - 1))


        fig, axes = plt.subplots(2, col, figsize=(2.2 * col, 5.0), dpi=300)
        if col == 1:
            axes = axes.reshape(2, 1)

        for c_idx in range(col):
            ax_clean = axes[0, c_idx]
            ax_blur = axes[1, c_idx]
            ax_clean.set_xticks([])
            ax_clean.set_yticks([])
            ax_blur.set_xticks([])
            ax_blur.set_yticks([])

            if c_idx >= len(items):
                ax_clean.axis("off")
                ax_blur.axis("off")
                continue

            sample = items[c_idx]
            image_clean = np.array(images[sample, 0], dtype=np.float32)

            if image_clean.max() > 1.0:
                image_clean = image_clean / 255.0

            image_blur = np.array(images[sample, 1], dtype=np.float32)
            if image_blur.max() > 1.0:
                image_blur = image_blur / 255.0

            #predicts probability of being fake for each model and gets baseline for first 2 the augmented for last
            p_clean_base = float(p_fake[base_model_idx, sample, 0])
            p_blur_base = float(p_fake[base_model_idx, sample, 1])
            p_blur_aug = float(p_fake[aug_model_idx, sample, 1])

            ax_clean.imshow(np.clip(image_clean, 0.0, 1.0), interpolation="nearest")
            ax_clean.set_title(f"SmallCNN: {p_clean_base:.2f}", fontsize=8, pad=16)
            for spine in ax_clean.spines.values():
                spine.set_visible(True)
                spine.set_color("#1F77B4")
                spine.set_linewidth(1.5)

            ax_blur.imshow(np.clip(image_blur, 0.0, 1.0), interpolation="nearest")
            ax_blur.set_title(f"SmallCNN: {p_blur_base:.2f}\n+Aug: {p_blur_aug:.2f}", fontsize=8, pad=16)
            for spine in ax_blur.spines.values():
                spine.set_visible(True)
                spine.set_color("#2CA02C")
                spine.set_linewidth(1.5)

            if c_idx == 0:
                ax_clean.set_ylabel("Clean", fontsize=9)
                ax_blur.set_ylabel("Blurred (σ=1)", fontsize=9)




            fig.suptitle(f"Blur Failure Examples: SmallCNN vs. Augmented ({split_name} Split)")
            fig.text(0.01, 0.01, f"Split: {split_name} | Corruption: Gaussian Blur | Metric: P(FAKE)", fontsize=9, color="#444444")

    else:
        failure_case_base = data.failure_cases("smallcnn", "blur")
        failure_case_aug = data.failure_cases("smallcnn_aug", "blur")
        items_base = _collect_items(failure_case_base, limit=max_per_row)
        items_aug = _collect_items(failure_case_aug, limit=max_per_row)

        col = max(len(items_base), len(items_aug), 1)
        fig, axes = plt.subplots(2, col, figsize=(2.2 * col, 5.0), dpi=300)
        if col == 1:
            axes = axes.reshape(2, 1)


        rows = [("SmallCNN", items_base), ("SmallCNN+Aug", items_aug)]

        for r_idx, (label, items) in enumerate(rows):
            for c_idx in range(col):
                ax = axes[r_idx, c_idx]
                ax.set_xticks([])
                ax.set_yticks([])

                if c_idx >= len(items):
                    ax.axis("off")
                    continue

                sample = items[c_idx]
                image_path = data.image_path(sample["path"])
                image = np.array(Image.open(image_path).convert("RGB"), dtype=np.float32) / 255.0

                ax.imshow(image, interpolation="nearest")
                p_fake_score = _cell_label(sample)
                if p_fake_score is not None:
                    ax.set_title(f"P(FAKE): {p_fake_score:.3f}", fontsize=8, pad=16)
                for spine in ax.spines.values():
                    spine.set_visible(True)
                    spine.set_color("#1F77B4")
                    spine.set_linewidth(1.5)

            axes[r_idx, 0].set_ylabel(label, fontsize=9)

        fig.suptitle(f"Blur Failure Examples: SmallCNN vs. Augmented ({split_name} Split)")
        fig.text(0.01, 0.01, f"Split: {split_name} | Corruption: Gaussian Blur | Metric: P(FAKE)", fontsize=9, color="#444444")

    fig.subplots_adjust(
        left=0.07,
        right=0.98,
        bottom=0.10,
        top=0.84,
        hspace=0.38,
        wspace=0.15,
    )
    out_path = data.figure_path("failure_grids.png")
    fig.savefig(out_path)
    plt.close(fig)
    return out_path