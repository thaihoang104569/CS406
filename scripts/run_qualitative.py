"""Qualitative Analysis for E5/Report:
t-SNE embedding comparison: E2 (Frozen CLIP) vs E4 (Prompted CLIP) on Sketchy test subset.

Output:
  - <out_dir>/fig6_tsne_e2_vs_e4.png

Usage:
    python scripts/run_qualitative.py \
        --sketchy_csv data_prep/splits/sketchy_zero_shot_splits.csv \
        --sketchy_root /kaggle/input/.../sketchy \
        --sketchy_photo_root /kaggle/input/.../sbir-cache-256-photos/sketchy \
        --e4_ckpt checkpoints/E4_tau007/prompts_best.pt \
        --out_dir results/E5/figures
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps
from sklearn.manifold import TSNE

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from sbir.deep.frozen import FrozenCLIPExtractor
from sbir.deep.prompt_clip import build_prompted_clip


TSNE_CLASSES = [
    "pear", "scissors", "helicopter", "dolphin",
    "giraffe", "door", "window", "saw",
]


def load_rgb(path: Path) -> Image.Image:
    with Image.open(path) as im:
        return ImageOps.exif_transpose(im).convert("RGB")


@torch.no_grad()
def encode_pils_e2(ext: FrozenCLIPExtractor, pils: List[Image.Image], batch_size: int = 64) -> np.ndarray:
    tensors = torch.stack([ext.preprocess(im) for im in pils])
    out = []
    for i in range(0, len(tensors), batch_size):
        out.append(ext.encode_image_batch(tensors[i : i + batch_size]).numpy())
    return np.concatenate(out, axis=0).astype(np.float32)


@torch.no_grad()
def encode_pils_e4(
    model, preprocess_eval, pils: List[Image.Image], branch: str, device: str, batch_size: int = 64
) -> np.ndarray:
    tensors = torch.stack([preprocess_eval(im) for im in pils])
    out = []
    for i in range(0, len(tensors), batch_size):
        b = tensors[i : i + batch_size].to(device)
        feat = model.encode_image(b, branch=branch).float().cpu().numpy()
        out.append(feat)
    return np.concatenate(out, axis=0).astype(np.float32)


def run_tsne_figure(
    df: pd.DataFrame,
    sketchy_root: Path,
    sketchy_photo_root: Path,
    ext_e2: FrozenCLIPExtractor,
    model_e4,
    preprocess_e4,
    out_path: Path,
    device: str,
    per_class_n: int = 25,
    seed: int = 42,
) -> None:
    rng = np.random.default_rng(seed)
    test_df = df[df["split"] == "test"]
    avail = sorted(test_df["category"].unique())
    classes = [c for c in TSNE_CLASSES if c in avail]
    if len(classes) < 6:
        classes = avail[:8]

    sk_pils, ph_pils, sk_labels, ph_labels = [], [], [], []
    for c in classes:
        sub_sk = test_df[(test_df["category"] == c) & (test_df["item_type"] == "sketch")]
        sub_ph = test_df[(test_df["category"] == c) & (test_df["item_type"] == "photo")]
        n_sk = min(per_class_n, len(sub_sk))
        n_ph = min(per_class_n, len(sub_ph))
        idx_sk = rng.choice(len(sub_sk), size=n_sk, replace=False)
        idx_ph = rng.choice(len(sub_ph), size=n_ph, replace=False)
        for rel in sub_sk.iloc[idx_sk]["filepath"]:
            sk_pils.append(load_rgb(sketchy_root / rel))
            sk_labels.append(c)
        for rel in sub_ph.iloc[idx_ph]["filepath"]:
            ph_pils.append(load_rgb(sketchy_photo_root / rel))
            ph_labels.append(c)

    print(f"[t-SNE] Encoding {len(sk_pils)} sketches + {len(ph_pils)} photos across {len(classes)} classes...")
    e2_sk = encode_pils_e2(ext_e2, sk_pils)
    e2_ph = encode_pils_e2(ext_e2, ph_pils)
    e4_sk = encode_pils_e4(model_e4, preprocess_e4, sk_pils, "sketch", device)
    e4_ph = encode_pils_e4(model_e4, preprocess_e4, ph_pils, "photo", device)

    e2_all = np.concatenate([e2_sk, e2_ph], axis=0)
    e4_all = np.concatenate([e4_sk, e4_ph], axis=0)
    all_labels = np.array(sk_labels + ph_labels)
    is_sketch = np.array([True] * len(sk_labels) + [False] * len(ph_labels))

    tsne_kwargs = dict(n_components=2, perplexity=30, init="pca", learning_rate="auto", random_state=seed)
    z_e2 = TSNE(**tsne_kwargs).fit_transform(e2_all)
    z_e4 = TSNE(**tsne_kwargs).fit_transform(e4_all)

    cmap = plt.get_cmap("tab10")
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.6))
    for ax, z, title in [
        (axes[0], z_e2, "E2 · CLIP đóng băng (tách theo miền sketch/ảnh)"),
        (axes[1], z_e4, "E4 · CLIP + Prompt + LayerNorm (gom theo lớp)"),
    ]:
        for ci, c in enumerate(classes):
            col = cmap(ci % 10)
            m_ph = (all_labels == c) & (~is_sketch)
            m_sk = (all_labels == c) & is_sketch
            ax.scatter(z[m_ph, 0], z[m_ph, 1], c=[col], marker="o", s=24, alpha=0.65, edgecolors="none")
            ax.scatter(z[m_sk, 0], z[m_sk, 1], c=[col], marker="^", s=34, alpha=0.85, edgecolors="k", linewidths=0.3)
        ax.set_title(title, fontsize=11)
        ax.set_xticks([])
        ax.set_yticks([])

    handles = []
    for ci, c in enumerate(classes):
        handles.append(
            plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=cmap(ci % 10), markersize=8, label=c)
        )
    handles.append(plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="gray", markersize=7, label="Photo (●)"))
    handles.append(plt.Line2D([0], [0], marker="^", color="w", markerfacecolor="gray", markeredgecolor="k", markersize=8, label="Sketch (▲)"))
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False, fontsize=9, bbox_to_anchor=(0.5, -0.02))

    plt.tight_layout(rect=[0, 0.08, 1, 1])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"[t-SNE] Saved {out_path}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate t-SNE comparison figure (E2 vs E4).")
    p.add_argument("--sketchy_csv", required=True)
    p.add_argument("--sketchy_root", required=True)
    p.add_argument("--sketchy_photo_root", required=True)
    p.add_argument("--e4_ckpt", default="checkpoints/E4_tau007/prompts_best.pt")
    p.add_argument("--out_dir", default="results/E5/figures")
    p.add_argument("--per_class_n", type=int, default=25)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    df = pd.read_csv(args.sketchy_csv)
    sketchy_root = Path(args.sketchy_root)
    sketchy_photo_root = Path(args.sketchy_photo_root)
    out_dir = Path(args.out_dir)

    ext_e2 = FrozenCLIPExtractor("ViT-B-32", "openai", device=args.device)
    model_e4, _, preprocess_e4 = build_prompted_clip("ViT-B-32", "openai", device=args.device)
    ckpt = torch.load(args.e4_ckpt, map_location=args.device, weights_only=False)
    model_e4.load_prompt_state_dict(ckpt["prompts"])
    model_e4.eval()

    run_tsne_figure(
        df, sketchy_root, sketchy_photo_root, ext_e2, model_e4, preprocess_e4,
        out_dir / "fig6_tsne_e2_vs_e4.png", args.device, per_class_n=args.per_class_n,
    )


if __name__ == "__main__":
    main()
