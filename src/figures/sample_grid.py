"""Sample images: a few REAL and a few FAKE validation images.

Data: data/splits/val.txt (read with src.dataset.read_split, labels via src.dataset.label_from_path); open images with data.image_path(...). Pick them reproducibly with random.Random(42).
Save: data.figure_path("sample_grid.png") and return that path.
Caption in the report must state the split and the metric.
"""

#To run
# python -m src.figures.sample_grid

from __future__ import annotations

from src.config import load_config, repo_path
from src.dataset import label_from_path, read_split
from src.figures import data

import random
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


def to_float_array(image: Image.Image) -> np.ndarray:
    img = np.array(image, dtype=np.float32)
    if img.ndim == 2:
        img = np.stack([img, img, img], axis=-1)
    if img.max() > 1.0:
        img /= 255.0
    return np.clip(img, 0.0, 1.0)

def _collect_from_split(max_per_class: int, split: str = "val") -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Pick max_per_class random REAL and FAKE images from the split file, reproducibly (seed 42)."""
    if split != "val":
        raise ValueError("sample_grid only shows validation images; the test set is evaluated once and not browsed")
    cfg = load_config()
    paths = read_split(repo_path(cfg["data"]["splits_dir"]) / f"{split}.txt")
    real_paths = [p for p in paths if label_from_path(p) == 0]
    fake_paths = [p for p in paths if label_from_path(p) == 1]

    rng = random.Random(42)
    chosen = {"real": rng.sample(real_paths, max_per_class), "fake": rng.sample(fake_paths, max_per_class)}

    def load(rel: str) -> np.ndarray:
        with Image.open(data.image_path(rel)) as im:
            return to_float_array(im.convert("RGB"))

    return [load(p) for p in chosen["real"]], [load(p) for p in chosen["fake"]]


def make(split: str = "val", max_per_class: int = 6):
    """Build a 2-row sample grid showing REAL and FAKE example images."""
    data.apply_style()

    real_imgs, fake_imgs = _collect_from_split(max_per_class, split=split)

    cols = max(len(real_imgs), len(fake_imgs), 1)
    fig, axes = plt.subplots(2, cols, figsize=(2.1 * cols, 4.3), dpi=300)
    if cols == 1:
        axes = axes.reshape(2, 1)

    rows = [(0, real_imgs, "REAL", "#2CA02C"), (1, fake_imgs, "FAKE", "#D62728"),]

    for r_idx, imgs, label, color in rows:
        for c_idx in range(cols):
            ax = axes[r_idx, c_idx]
            ax.set_xticks([])
            ax.set_yticks([])

            if c_idx >= len(imgs):
                ax.axis("off")
                continue

            ax.imshow(imgs[c_idx], interpolation="nearest")
            for spine in ax.spines.values():
                spine.set_visible(True)
                spine.set_color(color)
                spine.set_linewidth(1.5)

            if c_idx == 0:
                ax.set_ylabel(label, fontsize=9, fontweight="bold", color=color)

    # No figure title or footer: the report caption and the slide title describe the figure.
    fig.tight_layout()
    out_path = data.figure_path("sample_grid.png")
    fig.savefig(out_path)
    plt.close(fig)
    return out_path
