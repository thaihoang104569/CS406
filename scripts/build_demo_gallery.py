"""Encode the FULL Sketchy photo collection (train + val + test, 125 classes) for the demo.

The demo searches any photo, not only the 21 unseen test classes. Test photos already have
vectors from the E2-E4 runs (features/<run>/sketchy_test_photo.npy); this script encodes the
remaining train + val photos with each model's PHOTO encoder and writes, per model,
    features/<run>/sketchy_all_photo.npy   (N x 512 float16, L2-normalised, split-CSV order)
    features/<run>/sketchy_all_photo.csv   (item_id, category, split)
Test rows are copied from the existing test features, so they match the evaluated numbers.

One pass over the images serves every model (images are decoded once). Progress is saved
every --save_every batches, so an interrupted run resumes where it stopped.

    python scripts/build_demo_gallery.py --sketchy_root data/demogalary/sketchy/sketchy
    python scripts/build_demo_gallery.py ... --models E4 --limit 256     # quick speed test
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


class Photos(Dataset):
    def __init__(self, paths, tf):
        self.paths, self.tf = paths, tf

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        try:
            return self.tf(Image.open(self.paths[i]).convert("RGB")), True
        except Exception:  # unreadable file: zero vector, flagged
            return torch.zeros(3, 224, 224), False


def run_folder(mid):
    if mid == "E4":
        man = json.load(open(ROOT / "results/handoff/manifest.json", encoding="utf-8"))
        return man["e4_run"]
    return mid


def build_encoders(models):
    import open_clip

    from sbir.deep.prompt_clip import PromptedCLIP
    base, _, preprocess = open_clip.create_model_and_transforms("ViT-B-32", pretrained="openai")
    base.eval()
    tok = open_clip.get_tokenizer("ViT-B-32")
    enc = {}
    for mid in models:
        if mid == "E2":
            enc[mid] = lambda x, m=base: m.encode_image(x)
            continue
        folder = run_folder(mid)
        state = torch.load(ROOT / "checkpoints" / folder / "prompts_best.pt", map_location="cpu",
                           weights_only=False)["prompts"]
        m = PromptedCLIP(base, tok, num_prompts=state["num_prompts"], deep=state["deep"],
                         tune_layernorm=state.get("tune_layernorm", True))
        m.load_prompt_state_dict(state)
        m.eval()
        enc[mid] = m.encode_photo
    return enc, preprocess


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sketchy_root", required=True, help="raw Sketchy folder containing train/ and val/")
    ap.add_argument("--csv", default=str(ROOT / "data/splits/sketchy_zero_shot_splits.csv"))
    ap.add_argument("--models", nargs="+", default=["E2", "E3", "E4"])
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--threads", type=int, default=0, help="torch CPU threads (0 = default)")
    ap.add_argument("--save_every", type=int, default=20, help="batches between progress saves")
    ap.add_argument("--limit", type=int, default=0, help="encode only N new photos (speed test, no output)")
    args = ap.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)

    df = pd.read_csv(args.csv)
    photos = df[df.item_type == "photo"].reset_index(drop=True)[["item_id", "category", "split", "filepath"]]
    new = photos[photos.split != "test"].reset_index(drop=True)
    if args.limit:
        new = new.iloc[: args.limit]
    work = ROOT / "features" / "_demo_work"
    work.mkdir(parents=True, exist_ok=True)

    enc, preprocess = build_encoders(args.models)
    n = len(new)
    bufs, done_file = {}, work / "done.json"
    done = json.load(open(done_file)) if done_file.exists() and not args.limit else {}
    start = min(done.get(m, 0) for m in args.models) if done else 0
    for mid in args.models:
        p = work / f"{mid}_new.npy"
        bufs[mid] = (np.lib.format.open_memmap(p, mode="r+") if p.exists() and start and not args.limit
                     else np.lib.format.open_memmap(p, mode="w+", dtype=np.float16, shape=(n, 512)))
    bad = np.zeros(n, dtype=bool)
    paths = [os.path.join(args.sketchy_root, f) for f in new.filepath]
    loader = DataLoader(Photos(paths[start:], preprocess), batch_size=args.batch_size, num_workers=args.workers)
    print(f"{n:,} train+val photos to encode with {args.models}; starting at {start:,}", flush=True)

    t0, pos = time.time(), start
    with torch.no_grad():
        for b, (x, ok) in enumerate(loader, 1):
            for mid, f in enc.items():
                v = f(x).float()
                v = v / v.norm(dim=-1, keepdim=True).clamp_min(1e-12)
                bufs[mid][pos: pos + len(x)] = v.numpy().astype(np.float16)
            bad[pos: pos + len(x)] = ~ok.numpy()
            pos += len(x)
            if b % args.save_every == 0 or pos == n:
                rate = (pos - start) / (time.time() - t0)
                eta = (n - pos) / max(rate, 1e-9) / 60
                print(f"  {pos:,}/{n:,}  {rate:.1f} img/s  ~{eta:.0f} min left", flush=True)
                if not args.limit:
                    for m in bufs.values():
                        m.flush()
                    json.dump({m: pos for m in args.models}, open(done_file, "w"))
    if args.limit:
        print(f"speed test: {(pos - start) / (time.time() - t0):.1f} img/s for {len(enc)} models")
        return
    if bad.any():
        print(f"[warn] {bad.sum()} unreadable photos got zero vectors")

    test = photos[photos.split == "test"]
    for mid in args.models:
        folder = run_folder(mid)
        tf, tc = ROOT / "features" / folder / "sketchy_test_photo.npy", ROOT / "features" / folder / "sketchy_test_photo.csv"
        test_vec = pd.Series(list(np.load(tf)), index=pd.read_csv(tc).item_id)
        allv = np.empty((len(photos), 512), dtype=np.float16)
        is_test = (photos.split == "test").to_numpy()
        allv[~is_test] = np.asarray(bufs[mid])
        allv[is_test] = np.stack(test_vec.loc[test.item_id].to_numpy())
        out = ROOT / "features" / folder
        np.save(out / "sketchy_all_photo.npy", allv)
        photos[["item_id", "category", "split"]].to_csv(out / "sketchy_all_photo.csv", index=False)
        print(f"{mid}: {allv.shape} -> {out / 'sketchy_all_photo.npy'}")


if __name__ == "__main__":
    main()
