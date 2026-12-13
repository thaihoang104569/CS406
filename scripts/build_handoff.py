"""Acceptance check of the E1-E4 outputs and hand-off manifest for the demo / E6.

Scans what E1-E4 produced in this checkout, checks every artifact (exists, size, git-tracked,
npy shape vs csv rows, same gallery order across models, checkpoint archive is valid, metrics
present) and writes
    results/handoff/manifest.json      machine-readable: paths the demo loads, per model
    results/handoff/NGHIEM_THU.md      human-readable acceptance table (Vietnamese)

    python scripts/build_handoff.py

CPU only, no torch / open_clip needed. E4 is the tau chosen on val (same rule as E5).
Paths in the manifest are relative to the repository root.
"""

import datetime as dt
import hashlib
import json
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from run_e5_summary import select_tau, tau_runs  # noqa: E402

GALLERIES = {
    "sketchy_test": {"split_csv": "data/splits/sketchy_zero_shot_splits.csv", "dataset": "sketchy",
                     "photo_root_kaggle": "/kaggle/input/datasets/hongonthi/sbir-cache-256-photos/sketchy",
                     "sketch_root_kaggle": "/kaggle/input/datasets/hongonthi/sketchyextended/sketchy"},
    "flickr15k_test": {"split_csv": "data/splits/flickr15k_splits.csv", "dataset": "flickr15k",
                       "photo_root_kaggle": "/kaggle/input/datasets/hongonthi/sbir-cache-256-photos/flickr15k",
                       "sketch_root_kaggle": "/kaggle/input/datasets/hongonthi/flickr15k/Flickr15K"},
}


# ----------------------------------------------------------------------------- helpers
def rel(p: Path) -> str:
    return p.relative_to(ROOT).as_posix()


def tracked(p: Path) -> bool:
    r = subprocess.run(["git", "ls-files", "--error-unmatch", rel(p)], cwd=ROOT, capture_output=True)
    return r.returncode == 0


def sha12(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:12]


def mb(n):
    return f"{n / 1e6:.1f} MB" if n >= 1e5 else f"{n / 1e3:.0f} KB"


def git_head():
    r = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True)
    return r.stdout.strip() or "unknown"


def file_entry(p: Path, kind: str, needed_for: str, **extra):
    e = {"path": rel(p), "kind": kind, "needed_for": needed_for, "exists": p.exists()}
    if p.exists():
        e.update({"bytes": p.stat().st_size, "sha256_12": sha12(p), "git_tracked": tracked(p)})
    e.update(extra)
    return e


def check_features(feat_dir: Path, gallery: str, ref_csv_hash: dict):
    """Gallery photo features: npy header vs csv rows, unit norm, same item order as the other models."""
    npy, csv = feat_dir / f"{gallery}_photo.npy", feat_dir / f"{gallery}_photo.csv"
    e = {"npy": file_entry(npy, "features", "gallery index"), "csv": file_entry(csv, "features", "gallery index")}
    problems = []
    if not (npy.exists() and csv.exists()):
        problems.append("thiếu file features")
        e["ok"] = False
        e["problems"] = problems
        return e
    arr = np.load(npy, mmap_mode="r")
    df = pd.read_csv(csv)
    e.update({"shape": list(arr.shape), "dtype": str(arr.dtype)})
    if arr.shape[0] != len(df):
        problems.append(f"số dòng npy {arr.shape[0]} ≠ csv {len(df)}")
    norms = np.linalg.norm(np.asarray(arr[: min(500, len(arr))], dtype=np.float32), axis=1)
    e["norm_min_max"] = [round(float(norms.min()), 3), round(float(norms.max()), 3)]
    if abs(norms.mean() - 1) > 0.01:
        problems.append("vector chưa chuẩn hoá L2")
    if np.isnan(np.asarray(arr[:500], dtype=np.float32)).any():
        problems.append("có NaN")
    h = sha12(csv)
    ref_csv_hash.setdefault(gallery, h)
    e["same_order_as_other_models"] = h == ref_csv_hash[gallery]
    if not e["same_order_as_other_models"]:
        problems.append("thứ tự ảnh khác các mô hình khác")
    e["ok"] = not problems
    e["problems"] = problems
    return e


def check_checkpoint(p: Path):
    e = file_entry(p, "checkpoint", "query encoder (prompts + LayerNorm)")
    if p.exists():
        try:
            with zipfile.ZipFile(p) as z:
                names = z.namelist()
            e["torch_zip_ok"] = any(n.endswith("data.pkl") for n in names)
        except zipfile.BadZipFile:
            e["torch_zip_ok"] = False
    return e


def metric_summary(m: dict):
    out = {}
    for ds in GALLERIES:
        v = (m.get("results", {}).get(ds) or {}).get("visual")
        if v:
            out[ds] = {k: round(v[k], 4) for k in ("mAP@200", "mAP@200_topk_hit", "mAP", "P@10") if k in v}
    return out


# ----------------------------------------------------------------------------- models
def model_specs(sel):
    e4 = sel["folder"] if sel else None
    return [
        {"id": "E1", "name": "Canny + HOG + BoVW (K=1000, SPM 5000-D)", "results": "E1", "features": "E1",
         "encoder": {"type": "bovw", "code": "sbir/traditional (preprocess_sketch → extract_dense_hog → "
                                             "VisualCodebook.compute_spatial_pyramid); xem scripts/run_e1_baseline.py",
                     "weights": ["weights/E1/codebook_k1000.pkl"], "device": "CPU"}},
        {"id": "E2", "name": "CLIP ViT-B/32 đóng băng", "results": "E2", "features": "E2",
         "encoder": {"type": "clip_frozen", "code": "sbir/deep/frozen.py FrozenCLIPExtractor",
                     "weights": [], "open_clip": ["ViT-B-32", "openai"], "device": "CPU/GPU"}},
        {"id": "E3", "name": "CLIP + prompt + LayerNorm, chỉ L_tri", "results": "E3", "features": "E3",
         "encoder": {"type": "prompted_clip", "code": "sbir/deep/prompt_clip.py build_prompted_clip + "
                                                     "load_prompt_state_dict(torch.load(ckpt)['prompts'])",
                     "weights": ["checkpoints/E3/prompts_best.pt"], "open_clip": ["ViT-B-32", "openai"],
                     "device": "CPU/GPU"}},
        {"id": "E4", "name": f"CLIP + prompt + LayerNorm + L_cls (τ chọn theo val)", "results": e4, "features": e4,
         "encoder": {"type": "prompted_clip", "code": "như E3",
                     "weights": [f"checkpoints/{e4}/prompts_best.pt"] if e4 else [],
                     "open_clip": ["ViT-B-32", "openai"], "device": "CPU/GPU"}},
    ]


def check_model(spec, ref_csv_hash):
    m_path = ROOT / "results" / (spec["results"] or "_missing_") / "metrics.json"
    entry = {"id": spec["id"], "name": spec["name"], "encoder": spec["encoder"],
             "metrics_file": file_entry(m_path, "metrics", "báo cáo")}
    problems, warnings = [], []
    if m_path.exists():
        m = json.load(open(m_path, encoding="utf-8"))
        entry["git_commit_of_run"] = m.get("git_commit")
        entry["test_metrics"] = metric_summary(m)
        cfg = m.get("config", {})
        entry["run_config"] = {k: cfg[k] for k in ("model", "pretrained", "lambda_cls", "tau", "epochs", "lr",
                                                    "batch_size", "k_words") if k in cfg}
        if cfg.get("lambda_cls") == 0:
            entry["run_config"].pop("tau", None)  # tau only matters for L_cls
        if "best_epoch" in m:
            entry["run_config"]["best_epoch"] = m["best_epoch"]
            best_val = m.get("best_val_mAP@200")
            hist = m_path.with_name("history.json")
            if best_val is None and hist.exists():  # test-only run (--eval_only): val curve lives in history.json
                best_val = json.load(open(hist, encoding="utf-8")).get("best_val_mAP@200")
            entry["run_config"]["best_val_mAP@200"] = best_val
        if not entry["test_metrics"]:
            problems.append("metrics.json không có kết quả test")
        if m.get("git_commit") in (None, "unknown"):
            warnings.append("metrics.json không ghi git commit")
    else:
        problems.append("thiếu metrics.json")

    entry["weights"] = []
    for w in spec["encoder"]["weights"]:
        p = ROOT / w
        e = check_checkpoint(p) if p.suffix == ".pt" else file_entry(p, "weights", "query encoder")
        entry["weights"].append(e)
        if not e["exists"]:
            problems.append(f"thiếu {w}")
        elif not e.get("git_tracked"):
            warnings.append(f"{w} chưa có trong git")
        if e.get("torch_zip_ok") is False:
            problems.append(f"{w} không phải checkpoint torch hợp lệ")

    entry["gallery_features"] = {}
    fdir = ROOT / "features" / (spec["features"] or "_missing_")
    for g in GALLERIES:
        fe = check_features(fdir, g, ref_csv_hash)
        entry["gallery_features"][g] = fe
        for pr in fe["problems"]:
            if pr != "thiếu file features":
                problems.append(f"{g}: {pr}")
    missing = [g for g, fe in entry["gallery_features"].items() if not fe["npy"]["exists"]]
    if missing and len(missing) < len(GALLERIES):
        warnings.append("thiếu features gallery: " + ", ".join(missing))
    if len(missing) == len(GALLERIES):
        warnings.append("không có features gallery trên máy → demo phải tự mã hoá gallery "
                        f"(cần ảnh) hoặc tải features/{spec['features']}/ từ Kaggle")

    entry["problems"], entry["warnings"] = problems, warnings
    entry["status"] = "FAIL" if problems else ("WARN" if warnings else "OK")
    return entry


# ----------------------------------------------------------------------------- report
ICON = {"OK": "✅", "WARN": "⚠️", "FAIL": "❌"}


def write_md(man, out):
    L = ["# Nghiệm thu output E1–E4 (input cho demo / E6)", "",
         f"> Sinh tự động bởi `scripts/build_handoff.py` lúc {man['generated']} (commit `{man['git_head']}`). "
         "Bản máy đọc: `results/handoff/manifest.json`.", "",
         "## 1. Tổng quan", "",
         "| Mô hình | Trạng thái | Sketchy mAP@200 | Sketchy P@10 | Flickr15K mAP@200 | Bộ mã hoá truy vấn | Features gallery trên máy |",
         "|---|---|---|---|---|---|---|"]
    for m in man["models"]:
        tm = m.get("test_metrics", {})
        sk, fl = tm.get("sketchy_test", {}), tm.get("flickr15k_test", {})
        w = m["encoder"]["weights"]
        enc = ("open_clip " + "/".join(m["encoder"]["open_clip"])) if m["encoder"].get("open_clip") else ""
        if w:
            enc = (enc + " + " if enc else "") + ", ".join(f"`{x}`" for x in w)
        feats = ", ".join(g.split("_")[0] for g, fe in m["gallery_features"].items() if fe["ok"]) or "không có"
        L.append(f"| **{m['id']}** {m['name']} | {ICON[m['status']]} {m['status']} | {sk.get('mAP@200', '')} | "
                 f"{sk.get('P@10', '')} | {fl.get('mAP@200', '')} | {enc} | {feats} |")
    L += ["", f"**Mô hình mặc định cho demo: {man['recommended_default']}** — {man['recommended_reason']}", ""]

    L += ["## 2. Chi tiết từng file", "",
          "| Mô hình | File | Loại | Kích thước | Git | Kiểm tra |", "|---|---|---|---|---|---|"]
    for m in man["models"]:
        rows = [m["metrics_file"]] + m["weights"]
        for e in rows:
            chk = "có" if e["exists"] else "**THIẾU**"
            if e.get("torch_zip_ok") is not None:
                chk += ", checkpoint hợp lệ" if e["torch_zip_ok"] else ", **checkpoint hỏng**"
            L.append(f"| {m['id']} | `{e['path']}` | {e['kind']} | {mb(e['bytes']) if e['exists'] else ''} | "
                     f"{'✓' if e.get('git_tracked') else 'chỉ trên máy' if e['exists'] else ''} | {chk} |")
        for g, fe in m["gallery_features"].items():
            n = fe["npy"]
            if n["exists"]:
                chk = f"{fe['shape'][0]:,} × {fe['shape'][1]} {fe['dtype']}, norm {fe['norm_min_max']}"
                chk += ", cùng thứ tự ảnh" if fe["same_order_as_other_models"] else ", **khác thứ tự**"
                if fe["problems"]:
                    chk += " · " + "; ".join(fe["problems"])
                L.append(f"| {m['id']} | `{n['path']}` (+ .csv) | features | {mb(n['bytes'])} | chỉ trên máy | {chk} |")
            else:
                L.append(f"| {m['id']} | `{n['path']}` | features | | | **THIẾU** |")
    L.append("")

    L += ["## 3. Cấu hình của lượt chạy", "",
          "| Mô hình | Commit lượt chạy | Cấu hình |", "|---|---|---|"]
    for m in man["models"]:
        cfg = ", ".join(f"{k}={v}" for k, v in m.get("run_config", {}).items())
        L.append(f"| {m['id']} | `{m.get('git_commit_of_run', '')}` | {cfg} |")
    L.append("")

    L += ["## 4. Gallery dùng chung", "",
          "| Gallery | Split CSV | Số ảnh | Số lớp | Ảnh nhiễu | Ảnh gốc (Kaggle) |", "|---|---|---|---|---|---|"]
    for g, v in man["galleries"].items():
        L.append(f"| {g} | `{v['split_csv']}` | {v.get('n_photos', ''):,} | {v.get('n_classes', '')} | "
                 f"{v.get('n_distractor_photos', 0):,} | "
                 f"`{v['photo_root_kaggle']}` |")
    L += ["", "Đường dẫn ảnh = `photo_root` + cột `filepath` của split CSV (lọc `split == test`, "
          "`item_type == photo`). Thứ tự dòng trong `features/<model>/<gallery>_photo.csv` khớp `item_id` của split CSV.", ""]

    issues = [(m["id"], p) for m in man["models"] for p in m["problems"]]
    warns = [(m["id"], w) for m in man["models"] for w in m["warnings"]]
    L += ["## 5. Vấn đề cần xử lý trước khi làm demo", ""]
    if not issues and not warns:
        L.append("Không có.")
    L += [f"- ❌ **{i}**: {p}" for i, p in issues] + [f"- ⚠️ **{i}**: {w}" for i, w in warns]
    L += ["- ⚠️ **Features không nằm trong git** (`features/` bị `.gitignore`, ~26 MB mỗi mô hình): "
          "máy chạy demo cần nhận thư mục `features/` qua Kaggle dataset / Drive, hoặc mã hoá lại gallery.",
          "- ⚠️ **Ảnh gallery** không có trên máy (chỉ có trên Kaggle): demo chạy local cần tải cache 256 px "
          "của gallery test (Sketchy test ~10k ảnh, Flickr15K ~15k ảnh) hoặc chạy demo trên Kaggle.", "",
          "## 6. Cách demo nạp một mô hình", "",
          "```python",
          "import json, numpy as np, pandas as pd",
          "man = json.load(open('results/handoff/manifest.json', encoding='utf-8'))",
          "m = next(x for x in man['models'] if x['id'] == man['recommended_default'])",
          "g = m['gallery_features']['sketchy_test']",
          "gallery = np.load(g['npy']['path']).astype('float32')    # (N, 512), đã chuẩn hoá L2",
          "items = pd.read_csv(g['csv']['path'])                    # item_id, category (cùng thứ tự)",
          "# encoder: build_prompted_clip('ViT-B-32', 'openai'); model.load_prompt_state_dict(",
          "#          torch.load(m['encoder']['weights'][0], weights_only=False)['prompts'])",
          "# truy vấn: f = model.encode_sketch(x); top-k = argsort(-(gallery @ f))",
          "```"]
    (out / "NGHIEM_THU.md").write_text("\n".join(L) + "\n", encoding="utf-8")


def main():
    out = ROOT / "results" / "handoff"
    out.mkdir(parents=True, exist_ok=True)
    taus = tau_runs(ROOT / "results")
    sel = select_tau(taus)
    ref_csv_hash = {}
    models = [check_model(s, ref_csv_hash) for s in model_specs(sel)]

    galleries = {}
    for g, v in GALLERIES.items():
        info = dict(v)
        p = ROOT / v["split_csv"]
        if p.exists():
            df = pd.read_csv(p)
            ph = df[(df.split == "test") & (df.item_type == "photo")]
            cls = ph.category[ph.category != "__distractor__"]
            info.update({"n_photos": int(len(ph)), "n_classes": int(cls.nunique()),
                         "n_distractor_photos": int((ph.category == "__distractor__").sum()),
                         "split_csv_sha256_12": sha12(p)})
        galleries[g] = info

    trained = {m["id"]: m["run_config"].get("best_val_mAP@200") for m in models
               if m["status"] != "FAIL" and m.get("run_config", {}).get("best_val_mAP@200")}
    default = max(trained, key=trained.get) if trained else "E2"
    man = {"generated": dt.datetime.now().strftime("%Y-%m-%d %H:%M"), "git_head": git_head(),
           "tau_selection": [{k: v for k, v in r.items() if k != "curve"} for r in taus],
           "e4_run": sel["folder"] if sel else None,
           "recommended_default": default,
           "recommended_reason": (f"val mAP@200 cao nhất ({trained[default]:.3f}), đúng quy tắc chọn mô hình theo val."
                                  if trained else "chưa có mô hình train nào đạt nghiệm thu"),
           "galleries": galleries, "models": models}
    json.dump(man, open(out / "manifest.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2, default=str)
    write_md(man, out)
    for m in models:
        print(f"{m['id']:3s} {m['status']:4s} problems={m['problems']} warnings={m['warnings']}")
    print(f"default for demo: {default}\n-> {out}")


if __name__ == "__main__":
    main()
