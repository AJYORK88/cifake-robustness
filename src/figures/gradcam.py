"""Model interpretation (bonus): Grad-CAM heatmaps over images, clean vs corrupted, SmallCNN vs SmallCNN + augmentation.

Data: data.gradcam("blur", "fake") returns the arrays saved by src.gradcam:
  images (n, 2, 32, 32, 3) uint8 [clean, corrupted]; cams (models, n, 2, 32, 32) in [0, 1];
  p_fake (models, n, 2); models, conditions, groups, paths, labels.
Suggested: for a few "broken_by_corruption" images, show each image clean and corrupted with each model's
heatmap overlaid and its P(FAKE) in the title. The written explanation is what earns the bonus.
Save: data.figure_path("gradcam.png") and return that path.
Caption in the report must state the split (validation), the corruption, and which decision is explained.
"""
#To make graph
#python -m src.figures gradcam
from __future__ import annotations

from src.figures import data

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


def _load_rgb(path: str) -> np.ndarray:
    """Load an image from the dataset and return it as a (32, 32, 3) RGB array."""
    with Image.open(data.image_path(path)) as img:
        return np.array(img.convert("RGB"), dtype=np.float32) / 255.0  # normalize to [0, 1]


#Unindented the following functions to be at the same level as _load_rgb, since they are helper functions for the make function
def _normalize_cam(cam: np.ndarray) -> np.ndarray:
    arr=np.squeeze(np.array(cam, dtype=np.float32))
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D array for CAM, got shape {arr.shape}")
    vmin = float(np.min(arr))
    vmax = float(np.max(arr))
    if vmax > vmin:
        return (arr - vmin) / (vmax - vmin)
    return np.zeros_like(arr, dtype=np.float32)


def _overlay_cam(ax, image: np.ndarray, cam: np.ndarray, title: str) -> None:
    """Overlay a Grad-CAM heatmap on an image and display it on the given axis."""
    ax.imshow(image, interpolation="nearest")
    cam_normalized = _normalize_cam(cam)
    cam_resized = np.array(Image.fromarray((np.clip(cam_normalized, 0.0, 1.0) * 255).astype(np.uint8)).resize((image.shape[1], image.shape[0]), resample=Image.BILINEAR), dtype=np.float32) / 255.0
    ax.imshow(cam_resized, cmap="jet", alpha=0.4)
    ax.set_title(title, fontsize=8)
    ax.set_xticks([])
    ax.set_yticks([])


def make(split: str = "val", max_rows: int = 4):
    """Make the Grad-CAM figure for the given split (val or test)."""
    data.apply_style()

    gc = data.gradcam("blur", "fake")

    images = gc["images"]
    cams = gc["cams"]
    p_fake = gc["p_fake"]
    groups = gc["groups"]

    group_labels = [str(g) for g in np.array(groups).tolist()] 
    broken_by_corruption_indices = [i for i, g in enumerate(group_labels) if g =="broken_by_corruption" ]
    if not broken_by_corruption_indices:
        raise ValueError("No 'broken_by_corruption' images found in Grad-CAM data.")
    #clean_paths = gc_data.get("clean_paths", gc_data.get("paths", []))
    #blur_paths = gc_data.get("blur_paths", clean_paths)

    gc_blur = data.gradcam("blur", "fake")

    #p_clean_base = gc_blur.get("p_fake_clean_smallcnn", gc_blur.get("prob_clean_smallcnn", np.zeros(len(clean_paths))))
    #p_blur_base = gc_blur.get("p_fake_blur_smallcnn", gc_blur.get("prob_blur_smallcnn", np.zeros(len(blur_paths))))
    #p_blur_aug = gc_blur.get("p_fake_blur_smallcnn_aug", gc_blur.get("prob_blur_smallcnn_aug", np.zeros(len(blur_paths))))

    #cam_clean_base = gc_blur.get("cam_clean_smallcnn", np.zeros((len(clean_paths), 8, 8)))
    #cam_blur_base = gc_blur.get("cam_blur_smallcnn", np.zeros((len(blur_paths), 8, 8)))
    #cam_blur_aug = gc_blur.get("cam_blur_smallcnn_aug", np.zeros((len(blur_paths), 8, 8)))

    row_indices = broken_by_corruption_indices[:max_rows]
    n_rows = len(row_indices)
    fig, axes = plt.subplots(n_rows, 5, figsize=(11.5, 2.3 * n_rows), dpi=300)
    if n_rows == 1:
        axes = axes.reshape(1, 5)

    col_headers = [
        "Clean Image",
        "SmallCNN CAM",
        "Blurred Image",
        "SmallCNN CAM",
        "SmallCNN+Aug CAM",
    ]
    for c_idx, header in enumerate(col_headers):
        axes[0, c_idx].text(
            0.5,
            1.28,
            header,
            transform=axes[0, c_idx].transAxes,
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
        )

    for r_out, r_in in enumerate(row_indices):
        clean_idx = np.array(images[r_in, 0], dtype =np.float32) / 255.0
        blur_idx = np.array(images[r_in, 1], dtype =np.float32) / 255.0

        p_clean_base = float(p_fake[0, r_in, 0])
        p_blur_base = float(p_fake[0, r_in, 1])
        p_blur_aug = float(p_fake[1, r_in, 1])

        axes[r_out, 0].imshow(np.clip(clean_idx, 0.0, 1.0), interpolation="nearest")
        axes[r_out, 0].set_title(f"P(FAKE)={p_clean_base:.2f}", fontsize=8)
        axes[r_out, 0].set_xticks([])
        axes[r_out, 0].set_yticks([])

       
        _overlay_cam(
            axes[r_out, 1],
            np.clip(clean_idx, 0.0, 1.0),
            cams[0, r_in, 0],
            f"P(FAKE)={p_clean_base:.2f}",
        )

        axes[r_out, 2].imshow(np.clip(blur_idx, 0.0, 1.0), interpolation="nearest")
        axes[r_out, 2].set_title(f"P(FAKE)={p_blur_base:.2f}", fontsize=8)
        axes[r_out, 2].set_xticks([])
        axes[r_out, 2].set_yticks([])

        _overlay_cam(
            axes[r_out, 3],
            np.clip(blur_idx, 0.0, 1.0),
            cams[0, r_in, 1],
            f"P(FAKE)={p_blur_base:.2f}",
        )

        _overlay_cam(
            axes[r_out, 4],
            np.clip(blur_idx, 0.0, 1.0),
            cams[1, r_in, 1],
            f"P(FAKE)={p_blur_aug:.2f}",
        )

    split_name = "Validation" if split == "val" else "Test"
    fig.text(
        0.01,
        0.01,
        f"Split: {split_name} | Corruption: Blur | Decision: P(FAKE) Grad-CAM overlay (alpha=0.4).",
        fontsize=8,
        color="#444444",
    )
    fig.tight_layout(rect=[0, 0.03, 1, 0.95])
    out_path = data.figure_path("gradcam.png")
    fig.savefig(out_path)
    plt.close(fig)
    return out_path
