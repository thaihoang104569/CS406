"""E6 Evaluation Script: Real-world Self-Drawn Sketches (Canvas + Paper Photos).

Evaluates E1 (Canny+HOG+BoVW), E2 (Frozen CLIP), and E4 (CLIP + Prompt + LayerNorm)
on the custom E6 sketch dataset against the Sketchy 21-class unseen test gallery.

Subsets evaluated:
  - all                : 28 canvas + 18 preprocessed paper sketches
  - canvas             : 28 canvas sketches
  - paper_preprocessed : 18 paper sketches after morphological background removal
  - paper_raw          : 18 raw paper sketches (ablation for E2/E4)

Usage (Kaggle or local):
    python scripts/run_e6_custom.py \
        --e6_dir data/e6 \
        --feat_dir /kaggle/working/features \
        --e4_ckpt checkpoints/E4_tau003/prompts_best.pt \
        --e1_codebook weights/E1/codebook_k1000.pkl \
        --out_dir results/E6_tau003
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from sbir.deep.frozen import FrozenCLIPExtractor
from sbir.deep.prompt_clip import build_prompted_clip
from sbir.evaluate import evaluate_retrieval
from sbir.traditional.bovw import VisualCodebook
from sbir.traditional.features import extract_dense_hog
from sbir.traditional.preprocess import (
    preprocess_paper_sketch,
    preprocess_photo,
    preprocess_sketch,
)


def git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "--short", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        return "unknown"


def load_bgr_exif(path: Path) -> np.ndarray:
    """Load an image with PIL (honoring EXIF orientation) and return BGR uint8."""
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        rgb = np.array(im)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def load_rgb_pil(path: Path) -> Image.Image:
    with Image.open(path) as im:
        return ImageOps.exif_transpose(im).convert("RGB")


def load_e6_manifest(e6_dir: Path) -> pd.DataFrame:
    manifest_path = e6_dir / "manifest.csv"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing E6 manifest: {manifest_path}")
    df = pd.read_csv(manifest_path)
    required = {"item_id", "filepath", "category", "source"}
    if not required.issubset(df.columns):
        raise ValueError(f"manifest.csv must contain columns {sorted(required)}")
    return df


def load_gallery(feat_dir: Path, model_folder: str) -> Optional[Tuple[np.ndarray, pd.DataFrame]]:
    npy_path = feat_dir / model_folder / "sketchy_test_photo.npy"
    csv_path = feat_dir / model_folder / "sketchy_test_photo.csv"
    if not (npy_path.is_file() and csv_path.is_file()):
        return None
    feats = np.load(npy_path).astype(np.float32)
    items = pd.read_csv(csv_path)
    return feats, items


def encode_e1_gallery(
    sketchy_csv: Path,
    sketchy_photo_root: Path,
    codebook: VisualCodebook,
    out_dir: Path,
    workers: int = 4,
) -> Tuple[np.ndarray, pd.DataFrame]:
    """Encode Sketchy test photos with E1 codebook when precomputed features are absent."""
    df = pd.read_csv(sketchy_csv)
    photos = df[(df["split"] == "test") & (df["item_type"] == "photo")].reset_index(drop=True)
    dim = 5 * codebook.n_clusters

    def _encode_one(rel: str) -> np.ndarray:
        p = sketchy_photo_root / rel
        img = cv2.imread(str(p))
        if img is None:
            return np.zeros(dim, dtype=np.float32)
        edges = preprocess_photo(img, target_size=256)
        desc, pos = extract_dense_hog(edges)
        return codebook.compute_spatial_pyramid(desc, pos, img_size=256, levels=[1, 2], apply_idf=True)

    print(f"[E1] Encoding {len(photos)} Sketchy test gallery photos (workers={workers})...")
    vecs = np.empty((len(photos), dim), dtype=np.float32)
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for i, v in enumerate(ex.map(_encode_one, photos["filepath"])):
            vecs[i] = v
            if (i + 1) % 2000 == 0 or (i + 1) == len(photos):
                print(f"  [E1 gallery] {i + 1}/{len(photos)}")

    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "sketchy_test_photo.npy", vecs)
    items = photos[["item_id", "category"]].copy()
    if "filepath" in photos.columns:
        items["filepath"] = photos["filepath"]
    items.to_csv(out_dir / "sketchy_test_photo.csv", index=False)
    return vecs, items


def _load_sketchy_test_photos(sketchy_csv: Path) -> pd.DataFrame:
    df = pd.read_csv(sketchy_csv)
    return df[(df["split"] == "test") & (df["item_type"] == "photo")].reset_index(drop=True)


def encode_clip_gallery(
    photos: pd.DataFrame,
    sketchy_photo_root: Path,
    preprocess_fn,
    encode_batch_fn,
    out_dir: Path,
    batch_size: int = 128,
    tag: str = "CLIP",
) -> Tuple[np.ndarray, pd.DataFrame]:
    """Encode Sketchy test photos with E2/E4 when precomputed gallery features are absent."""
    from torch.utils.data import DataLoader, Dataset

    class _PhotoDS(Dataset):
        def __init__(self, rels: List[str]):
            self.rels = rels

        def __len__(self) -> int:
            return len(self.rels)

        def __getitem__(self, i: int):
            p = sketchy_photo_root / self.rels[i]
            return preprocess_fn(load_rgb_pil(p))

    ds = _PhotoDS(photos["filepath"].tolist())
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)
    print(f"[{tag}] Encoding {len(photos)} Sketchy test gallery photos...")
    chunks = []
    done = 0
    for batch in loader:
        chunks.append(encode_batch_fn(batch))
        done += len(batch)
        if done % 2560 == 0 or done == len(photos):
            print(f"  [{tag} gallery] {done}/{len(photos)}")

    vecs = np.concatenate(chunks, axis=0).astype(np.float32)
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "sketchy_test_photo.npy", vecs.astype(np.float16))
    items = photos[["item_id", "category", "filepath"]].copy()
    items.to_csv(out_dir / "sketchy_test_photo.csv", index=False)
    return vecs, items


def prepare_e6_inputs(df: pd.DataFrame, e6_dir: Path) -> Dict[str, List]:
    """Prepare raw PIL, preprocessed white-bg PIL, and E1 256x256 edge maps."""
    raw_pils: List[Image.Image] = []
    clean_pils: List[Image.Image] = []
    e1_edges: List[np.ndarray] = []

    for _, row in df.iterrows():
        path = e6_dir / row["filepath"]
        raw_pil = load_rgb_pil(path)
        raw_pils.append(raw_pil)

        if row["source"] == "paper":
            bgr = load_bgr_exif(path)
            white_bg = preprocess_paper_sketch(bgr, target_size=512)
            clean_pil = Image.fromarray(white_bg).convert("RGB")
            edge_map = preprocess_sketch(white_bg, target_size=256)
        else:
            clean_pil = raw_pil
            bgr = load_bgr_exif(path)
            edge_map = preprocess_sketch(bgr, target_size=256)

        clean_pils.append(clean_pil)
        e1_edges.append(edge_map)

    return {"raw_pil": raw_pils, "clean_pil": clean_pils, "e1_edges": e1_edges}


def encode_clip_frozen(extractor: FrozenCLIPExtractor, pils: List[Image.Image], batch_size: int = 32) -> np.ndarray:
    tensors = torch.stack([extractor.preprocess(im) for im in pils])
    feats = []
    for i in range(0, len(tensors), batch_size):
        feats.append(extractor.encode_image_batch(tensors[i : i + batch_size]).numpy())
    return np.concatenate(feats, axis=0).astype(np.float32)


@torch.no_grad()
def encode_clip_prompted(model, preprocess_eval, pils: List[Image.Image], device: str, batch_size: int = 32) -> np.ndarray:
    tensors = torch.stack([preprocess_eval(im) for im in pils])
    feats = []
    for i in range(0, len(tensors), batch_size):
        batch = tensors[i : i + batch_size].to(device)
        out = model.encode_sketch(batch).float().cpu().numpy()
        feats.append(out)
    return np.concatenate(feats, axis=0).astype(np.float32)


def encode_e1_queries(codebook: VisualCodebook, edge_maps: List[np.ndarray]) -> np.ndarray:
    vecs = []
    for edge in edge_maps:
        desc, pos = extract_dense_hog(edge)
        vecs.append(codebook.compute_spatial_pyramid(desc, pos, img_size=256, levels=[1, 2], apply_idf=True))
    return np.stack(vecs, axis=0).astype(np.float32)


def eval_subset(
    sim: np.ndarray,
    query_labels: np.ndarray,
    gallery_labels: np.ndarray,
    mask: np.ndarray,
) -> Dict[str, float]:
    if not np.any(mask):
        return {}
    metrics = evaluate_retrieval(
        sim[mask],
        query_labels[mask],
        gallery_labels,
        top_k_list=[10, 100, 200],
        map_cutoff=200,
    )
    return {k: round(float(v), 4) for k, v in metrics.items()}


def save_paper_preprocess_figure(df: pd.DataFrame, e6_dir: Path, out_path: Path, max_samples: int = 4) -> None:
    import matplotlib.pyplot as plt

    paper_df = df[df["source"] == "paper"].head(max_samples)
    if paper_df.empty:
        return

    fig, axes = plt.subplots(len(paper_df), 2, figsize=(7, 3.0 * len(paper_df)))
    if len(paper_df) == 1:
        axes = np.expand_dims(axes, axis=0)

    for idx, (_, row) in enumerate(paper_df.iterrows()):
        p = e6_dir / row["filepath"]
        raw_pil = load_rgb_pil(p)
        bgr = load_bgr_exif(p)
        clean = preprocess_paper_sketch(bgr, target_size=512)

        axes[idx, 0].imshow(raw_pil)
        axes[idx, 0].set_title(f"{row['category']} (ảnh giấy gốc)")
        axes[idx, 0].axis("off")

        axes[idx, 1].imshow(clean, cmap="gray")
        axes[idx, 1].set_title("Sau Closing + Adaptive Threshold")
        axes[idx, 1].axis("off")

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def save_summary_bar_figure(results: Dict, out_path: Path) -> None:
    import matplotlib.pyplot as plt

    models = [m for m in ("E1", "E2", "E4") if m in results]
    subsets = ["canvas", "paper_preprocessed", "all"]
    labels = ["Canvas (28)", "Giấy đã xử lý (18)", "Tổng E6 (46)"]

    x = np.arange(len(subsets))
    width = 0.25
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for i, m in enumerate(models):
        vals = [results[m].get(s, {}).get("mAP@200", 0.0) for s in subsets]
        bars = ax.bar(x + (i - (len(models) - 1) / 2) * width, vals, width, label=m)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.3f}", ha="center", va="bottom", fontsize=8)

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("mAP@200")
    ax.set_ylim(0, 1.05)
    ax.set_title("E6: So sánh mAP@200 trên sketch tự vẽ (gallery Sketchy test)")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def save_top5_examples_figure(
    df: pd.DataFrame,
    e6_dir: Path,
    sim_e4: np.ndarray,
    gallery_items: pd.DataFrame,
    sketchy_photo_root: Path,
    out_path: Path,
    n_canvas: int = 3,
    n_paper: int = 3,
) -> None:
    import matplotlib.pyplot as plt

    if "filepath" not in gallery_items.columns:
        print("[E6] Skip fig_e6_top5_examples.png (gallery CSV has no filepath column).")
        return

    chosen_idx: List[int] = []
    for src, cnt in (("canvas", n_canvas), ("paper", n_paper)):
        idxs = df.index[df["source"] == src].tolist()
        if idxs:
            step = max(1, len(idxs) // cnt)
            chosen_idx.extend(idxs[::step][:cnt])

    if not chosen_idx:
        return

    fig, axes = plt.subplots(len(chosen_idx), 6, figsize=(13, 2.3 * len(chosen_idx)))
    if len(chosen_idx) == 1:
        axes = np.expand_dims(axes, axis=0)

    for r, qi in enumerate(chosen_idx):
        row = df.iloc[qi]
        q_img = load_rgb_pil(e6_dir / row["filepath"])
        axes[r, 0].imshow(q_img)
        axes[r, 0].set_title(f"[{row['source']}]\n{row['category']}", fontsize=9)
        axes[r, 0].axis("off")

        top5 = np.argsort(-sim_e4[qi])[:5]
        for c, gi in enumerate(top5, start=1):
            g_row = gallery_items.iloc[gi]
            g_path = sketchy_photo_root / g_row["filepath"]
            ok = g_row["category"] == row["category"]
            if g_path.is_file():
                axes[r, c].imshow(load_rgb_pil(g_path))
            axes[r, c].set_title(f"{g_row['category']} ({'OK' if ok else 'X'})", fontsize=8, color="green" if ok else "red")
            axes[r, c].axis("off")

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run E6 evaluation on custom canvas + paper sketches.")
    p.add_argument("--e6_dir", default="data/e6", help="Directory containing manifest.csv, canvas/, paper/")
    p.add_argument("--feat_dir", default="features", help="Root dir containing E1/, E2/, E4_tau003/ gallery features")
    p.add_argument("--e1_folder", default="E1")
    p.add_argument("--e2_folder", default="E2")
    p.add_argument("--e4_folder", default="E4_tau003")
    p.add_argument("--e1_codebook", default="weights/E1/codebook_k1000.pkl")
    p.add_argument("--e4_ckpt", default="checkpoints/E4_tau003/prompts_best.pt")
    p.add_argument("--encode_e1_gallery", action="store_true", help="Encode E1 Sketchy test gallery if missing")
    p.add_argument("--sketchy_csv", default="", help="Path to sketchy_zero_shot_splits.csv (needed if --encode_e1_gallery)")
    p.add_argument("--sketchy_photo_root", default="", help="Path to Sketchy test photos (for E1 gallery or top-5 figures)")
    p.add_argument("--out_dir", default="results/E6_tau003")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    e6_dir = Path(args.e6_dir)
    feat_dir = Path(args.feat_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = load_e6_manifest(e6_dir)
    print(f"[E6] Loaded {len(df)} queries from {e6_dir / 'manifest.csv'}")
    print(df["source"].value_counts().to_dict())

    inputs = prepare_e6_inputs(df, e6_dir)
    query_labels = df["category"].to_numpy()
    mask_all = np.ones(len(df), dtype=bool)
    mask_canvas = (df["source"] == "canvas").to_numpy()
    mask_paper = (df["source"] == "paper").to_numpy()

    results: Dict[str, Dict] = {}
    per_query_rows: List[Dict] = []

    # ---- E1 ----
    e1_cb_path = Path(args.e1_codebook)
    e1_gal = load_gallery(feat_dir, args.e1_folder)
    if e1_gal is None and args.encode_e1_gallery and e1_cb_path.is_file() and args.sketchy_csv and args.sketchy_photo_root:
        cb = VisualCodebook.load(e1_cb_path)
        e1_gal = encode_e1_gallery(
            Path(args.sketchy_csv),
            Path(args.sketchy_photo_root),
            cb,
            feat_dir / args.e1_folder,
            workers=args.workers,
        )
    if e1_gal is not None and e1_cb_path.is_file():
        cb = VisualCodebook.load(e1_cb_path)
        g_feats, g_items = e1_gal
        q_feats = encode_e1_queries(cb, inputs["e1_edges"])
        sim = q_feats @ g_feats.T
        g_labels = g_items["category"].to_numpy()
        results["E1"] = {
            "all": eval_subset(sim, query_labels, g_labels, mask_all),
            "canvas": eval_subset(sim, query_labels, g_labels, mask_canvas),
            "paper_preprocessed": eval_subset(sim, query_labels, g_labels, mask_paper),
        }
        print("[E1]", results["E1"])
    else:
        print("[E1] Skipped (missing gallery features or codebook).")

    # ---- E2 ----
    ext = FrozenCLIPExtractor("ViT-B-32", "openai", device=args.device)
    e2_gal = load_gallery(feat_dir, args.e2_folder)
    if e2_gal is None and args.sketchy_csv and args.sketchy_photo_root:
        photos_df = _load_sketchy_test_photos(Path(args.sketchy_csv))
        e2_gal = encode_clip_gallery(
            photos_df,
            Path(args.sketchy_photo_root),
            ext.preprocess,
            lambda b: ext.encode_image_batch(b).numpy(),
            feat_dir / args.e2_folder,
            tag="E2",
        )
    if e2_gal is not None:
        g_feats, g_items = e2_gal
        g_labels = g_items["category"].to_numpy()
        q_clean = encode_clip_frozen(ext, inputs["clean_pil"])
        q_raw = encode_clip_frozen(ext, inputs["raw_pil"])
        sim_clean = q_clean @ g_feats.T
        sim_raw = q_raw @ g_feats.T
        results["E2"] = {
            "all": eval_subset(sim_clean, query_labels, g_labels, mask_all),
            "canvas": eval_subset(sim_clean, query_labels, g_labels, mask_canvas),
            "paper_preprocessed": eval_subset(sim_clean, query_labels, g_labels, mask_paper),
            "paper_raw": eval_subset(sim_raw, query_labels, g_labels, mask_paper),
        }
        print("[E2]", results["E2"])
    else:
        print("[E2] Skipped (missing gallery features and sketchy_csv/sketchy_photo_root).")

    # ---- E4 ----
    e4_gal = load_gallery(feat_dir, args.e4_folder)
    e4_ckpt_path = Path(args.e4_ckpt)
    sim_e4 = None
    e4_items = None
    if e4_ckpt_path.is_file() and (e4_gal is not None or (args.sketchy_csv and args.sketchy_photo_root)):
        model, _, preprocess_eval = build_prompted_clip("ViT-B-32", "openai", device=args.device)
        ckpt = torch.load(e4_ckpt_path, map_location=args.device, weights_only=False)
        model.load_prompt_state_dict(ckpt["prompts"])
        model.eval()

        if e4_gal is None:
            photos_df = _load_sketchy_test_photos(Path(args.sketchy_csv))

            @torch.no_grad()
            def _encode_e4_batch(b: torch.Tensor) -> np.ndarray:
                b = b.to(args.device, non_blocking=True)
                with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=args.device.startswith("cuda")):
                    out = model.encode_photo(b)
                return out.float().cpu().numpy()

            e4_gal = encode_clip_gallery(
                photos_df,
                Path(args.sketchy_photo_root),
                preprocess_eval,
                _encode_e4_batch,
                feat_dir / args.e4_folder,
                tag="E4",
            )

        g_feats, g_items = e4_gal
        e4_items = g_items
        g_labels = g_items["category"].to_numpy()

        q_clean = encode_clip_prompted(model, preprocess_eval, inputs["clean_pil"], args.device)
        q_raw = encode_clip_prompted(model, preprocess_eval, inputs["raw_pil"], args.device)
        sim_clean = q_clean @ g_feats.T
        sim_raw = q_raw @ g_feats.T
        sim_e4 = sim_clean
        results["E4"] = {
            "all": eval_subset(sim_clean, query_labels, g_labels, mask_all),
            "canvas": eval_subset(sim_clean, query_labels, g_labels, mask_canvas),
            "paper_preprocessed": eval_subset(sim_clean, query_labels, g_labels, mask_paper),
            "paper_raw": eval_subset(sim_raw, query_labels, g_labels, mask_paper),
        }
        print("[E4]", results["E4"])

        # Per-query top-5 summary for E4
        for qi, row in df.iterrows():
            top5 = np.argsort(-sim_clean[qi])[:5]
            top5_cats = [str(g_items.iloc[gi]["category"]) for gi in top5]
            per_query_rows.append({
                "item_id": row["item_id"],
                "source": row["source"],
                "category": row["category"],
                "hit_at_1": int(top5_cats[0] == row["category"]),
                "hits_in_top5": sum(1 for c in top5_cats if c == row["category"]),
                "top5_categories": "|".join(top5_cats),
            })
    else:
        print("[E4] Skipped (missing gallery features or checkpoint).")

    # Save metrics.json
    payload = {
        "experiment": "E6_custom_sketches",
        "git_commit": git_commit(),
        "n_total": int(len(df)),
        "n_canvas": int(mask_canvas.sum()),
        "n_paper": int(mask_paper.sum()),
        "results": results,
    }
    with open(out_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    # Save summary.csv
    summary_rows = []
    for m, subs in results.items():
        for sub_name, metrics in subs.items():
            summary_rows.append({"model": m, "subset": sub_name, **metrics})
    if summary_rows:
        pd.DataFrame(summary_rows).to_csv(out_dir / "summary.csv", index=False)

    if per_query_rows:
        pd.DataFrame(per_query_rows).to_csv(out_dir / "per_query.csv", index=False)

    # Figures
    fig_dir = out_dir / "figures"
    save_paper_preprocess_figure(df, e6_dir, fig_dir / "fig_e6_paper_preprocess.png")
    if results:
        save_summary_bar_figure(results, fig_dir / "fig_e6_bar.png")
    if sim_e4 is not None and e4_items is not None and args.sketchy_photo_root:
        # Attach filepaths from sketchy_csv if missing in gallery CSV
        if "filepath" not in e4_items.columns and args.sketchy_csv:
            full_df = pd.read_csv(args.sketchy_csv)
            e4_items = e4_items.merge(full_df[["item_id", "filepath"]], on="item_id", how="left")
        save_top5_examples_figure(
            df, e6_dir, sim_e4, e4_items, Path(args.sketchy_photo_root), fig_dir / "fig_e6_top5_examples.png"
        )

    print(f"[E6] Done. Outputs written to {out_dir}")


if __name__ == "__main__":
    main()
