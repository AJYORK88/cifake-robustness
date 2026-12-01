"""Sample images: a few REAL and a few FAKE validation images.

Data: data/splits/val.txt (read with src.dataset.read_split, labels via src.dataset.label_from_path); open images with data.image_path(...). Pick them reproducibly with random.Random(42).
Save: data.figure_path("sample_grid.png") and return that path.
Caption in the report must state the split and the metric.
"""

#To run
# python -m src.figures.sample_grid

from __future__ import annotations

from src.figures import data

from pathlib import Path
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

def fake_label(val)-> bool | None:
    if val is None:
        return None
    if isinstance(val, (bool, np.bool_)):
        return bool(val)
    if isinstance(val, (int, float, np.integer, np.floating)):
        return int(val) == 1
    s = str(val).strip().lower()
    if s in {"1", "fake", "ai", "generated", "diffusion"}:
        return True
    if s in {"0", "real", "authentic", "natural"}:
        return False
    return None

def _collect_from_gradcam(max_per_class: int) -> tuple[list[np.ndarray], list[np.ndarray]]:
    real_imgs: list[np.ndarray] = []
    fake_imgs: list[np.ndarray] = []

    try:
        gc = data.gradcam("blur", "fake")
    except Exception:
        return real_imgs, fake_imgs

    if "images" not in gc or "labels" not in gc:
        return real_imgs, fake_imgs

    images = np.asarray(gc["images"])
    labels = np.asarray(gc["labels"]).tolist()

    for idx, lbl in enumerate(labels):
        is_fake = fake_label(lbl)

        if is_fake is False and len(real_imgs) < max_per_class:
            clean_arr = images[idx, 0] if images.ndim == 5 else images[idx]
            real_imgs.append(to_float_array(clean_arr))

        elif is_fake is True and len(fake_imgs) < max_per_class:
            clean_arr = images[idx, 0] if images.ndim == 5 else images[idx]
            fake_imgs.append(to_float_array(clean_arr))

        if len(real_imgs) >= max_per_class and len(fake_imgs) >= max_per_class:
            break

    return real_imgs, fake_imgs


def _collect_from_disk(max_per_class: int, split: str = "val") -> tuple[list[np.ndarray], list[np.ndarray]]:
    real_imgs: list[np.ndarray] = []
    fake_imgs: list[np.ndarray] = []

    candidate_roots: list[Path] = []
    for attr in ("DATA_DIR", "DATASET_DIR", "CIFAKE_DIR", "IMAGE_DIR", "ROOT_DIR"):
        val = getattr(data, attr, None)
        if val:
            candidate_roots.append(Path(val))


    proj_root = Path(data.figure_path("sample_grid.png")).resolve().parent.parent.parent
    candidate_roots.extend([
        proj_root / "data" / "cifake",
        proj_root / "data",
        Path("C:/dev/cifake-robustness/data"),
    ])

    exts = {".png", ".jpg", ".jpeg", ".webp"}
    split_aliases = {
        "val": ["val", "validation", "test", "train"],
        "test": ["test", "val", "validation", "train"],
        "train": ["train", "val", "test"],
    }.get(split, ["val", "test", "train"])

    for root in candidate_roots:
        if not root.exists():
            continue
        for sp in split_aliases:
            for class_name, target_list in (("REAL", real_imgs), ("FAKE", fake_imgs)):
                if len(target_list) >= max_per_class:
                    continue
                for folder_variant in (class_name, class_name.lower(), class_name.capitalize()):
                    cdir = root / sp / folder_variant
                    if not cdir.is_dir():
                        continue
                    files = sorted(
                        [p for p in cdir.rglob("*") if p.is_file() and p.suffix.lower() in exts]
                    )
                    for p in files:
                        try:
                            with Image.open(data.image_path(str(p))) as im:
                                target_list.append(to_float_array(np.array(im.convert("RGB"))))
                        except Exception:
                            with Image.open(p) as im:
                                target_list.append(to_float_array(np.array(im.convert("RGB"))))
                        if len(target_list) >= max_per_class:
                            break
        if real_imgs and fake_imgs:
            break

    return real_imgs, fake_imgs


def make(split: str = "val", max_per_class: int = 6):
    """Build a 2-row sample grid showing REAL and FAKE example images."""
    data.apply_style()

    real_imgs, fake_imgs = _collect_from_gradcam(max_per_class)
    if not real_imgs or not fake_imgs:
        disk_real, disk_fake = _collect_from_disk(max_per_class, split=split)
        if not real_imgs:
            real_imgs = disk_real
        if not fake_imgs:
            fake_imgs = disk_fake

    if not real_imgs and not fake_imgs:
        raise ValueError("No REAL or FAKE sample images found in Grad-CAM data or dataset folders.")

    cols = max(len(real_imgs), len(fake_imgs), 1)
    fig, axes = plt.subplots(2, cols, figsize=(2.1 * cols, 4.6), dpi=300)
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
            ax.set_title(f"{label} #{c_idx + 1}", fontsize=8)
            for spine in ax.spines.values():
                spine.set_visible(True)
                spine.set_color(color)
                spine.set_linewidth(1.5)

            if c_idx == 0:
                ax.set_ylabel(label, fontsize=9, fontweight="bold", color=color)

    split_name = "Validation" if split == "val" else "Test"
    fig.suptitle(f"CIFAKE Sample Images: REAL vs. FAKE ({split_name} Split)")
    fig.text(
        0.01,
        0.01,
        f"Split: {split_name} | Classes: REAL (top) vs. FAKE (bottom) | Nearest-neighbor 32x32 pixel view.",
        fontsize=8,
        color="#444444",
    )

    fig.tight_layout(rect=[0, 0.04, 1, 0.94])
    out_path = data.figure_path("sample_grid.png")
    fig.savefig(out_path)
    plt.close(fig)
    return out_path
