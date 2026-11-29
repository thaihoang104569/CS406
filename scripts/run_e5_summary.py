"""E5: comparison of all experiments (accuracy + cost) and error analysis.

Runs on CPU, no torch. Reads what the other experiments already produced:
    results/<exp>/metrics.json, results/<exp>/history.json, features/<exp>/*.npy|csv
and writes results/E5/ (tables .csv/.md, summary.json) and results/E5/figures/*.png.

    python scripts/run_e5_summary.py                      # everything available locally
    python scripts/run_e5_summary.py --skip_verify        # faster: no metric recomputation
    # qualitative grids need the images (e.g. on Kaggle):
    python scripts/run_e5_summary.py --sketchy_root .../sketchy --sketchy_photo_root .../cache/sketchy

Experiments whose results folder is missing are skipped, so the script works on
any subset (e.g. E4_tau007 exists only on the machine that downloaded it).
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sbir.evaluate import evaluate_retrieval  # noqa: E402

DISTRACTOR = "__distractor__"
DATASETS = [("sketchy_test", "Sketchy (21 lớp unseen)"), ("flickr15k_test", "Flickr15K (33 lớp)")]
METRICS = ["mAP", "mAP@200", "mAP@200_topk_hit", "P@10", "P@100", "P@200"]

# id, label, results folder, metrics block, short description. Fixed order = fixed colour.
EXPS = [
    ("E1", "E1 Canny+HOG+BoVW", "E1", "visual", "Đặc trưng thủ công, CPU"),
    ("E2", "E2 CLIP đóng băng", "E2", "visual", "CLIP ViT-B/32, không train"),
    ("E2-text", "E2 biến thể văn bản", "E2", "text_variant", "Sketch -> tên lớp -> ảnh (cần biết tên lớp gallery)"),
    ("E3", "E3 +prompt+LN, L_tri", "E3", "visual", "Prompt + LayerNorm, chỉ triplet (λ=0)"),
    ("E4", "E4 +L_cls τ=0.01", "E4", "visual", "Cấu hình bài báo, λ=0.5, τ=0.01"),
    ("E4_tau007", "E4 +L_cls τ=0.07", "E4_tau007", "visual", "λ=0.5, τ=0.07"),
]
TRAINED = ["E3", "E4", "E4_tau007"]
# Reference categorical palette (light mode), assigned per experiment in fixed order.
COLORS = {"E1": "#2a78d6", "E2": "#eb6834", "E2-text": "#1baf7a", "E3": "#eda100",
          "E4": "#e87ba4", "E4_tau007": "#008300"}
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3de"


# ----------------------------------------------------------------------------- loading
def load_json(p):
    return json.load(open(p, encoding="utf-8")) if p.exists() else None


def load_runs(res_dir):
    runs = {}
    for eid, label, folder, block, desc in EXPS:
        m = load_json(res_dir / folder / "metrics.json")
        if m is None:
            print(f"[skip] {eid}: {res_dir / folder} not found")
            continue
        if not any(block in (m["results"].get(ds) or {}) for ds, _ in DATASETS):
            continue
        runs[eid] = {"label": label, "folder": folder, "block": block, "desc": desc,
                     "metrics": m, "history": load_json(res_dir / folder / "history.json")}
    return runs


def per_class(m, ds):
    r = m["results"].get(ds, {})
    return r.get("per_class_visual") or r.get("per_class") or {}


def load_feats(feat_dir, folder, ds):
    out = {}
    for kind in ("sketch", "photo"):
        npy, csv = feat_dir / folder / f"{ds}_{kind}.npy", feat_dir / folder / f"{ds}_{kind}.csv"
        if not (npy.exists() and csv.exists()):
            return None
        out[kind] = (np.load(npy).astype(np.float32), pd.read_csv(csv))
        assert len(out[kind][0]) == len(out[kind][1]), f"{npy}: rows != csv rows"
    return out


# ----------------------------------------------------------------------------- tables
def fmt(x, nd=3):
    return "" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{nd}f}"


def md_table(df, floatfmt=3):
    cols = list(df.columns)
    lines = ["| " + " | ".join(str(c) for c in cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(fmt(v, floatfmt) if isinstance(v, float) else str(v) for v in r) + " |")
    return "\n".join(lines)


def main_table(runs):
    rows = []
    for eid, run in runs.items():
        for ds, _ in DATASETS:
            v = run["metrics"]["results"].get(ds, {}).get(run["block"])
            if v:
                rows.append({"exp": eid, "method": run["label"], "dataset": ds, **{k: v.get(k) for k in METRICS}})
    return pd.DataFrame(rows)


def ablation_table(main):
    """E1 -> E2 -> E3 -> E4 deltas on mAP@200 (min_r_k)."""
    chain = [("E1", "E2", "Học sâu thay đặc trưng thủ công"),
             ("E2", "E3", "+ prompt, LayerNorm, triplet"),
             ("E3", "E4", "+ L_cls (τ=0.01, cấu hình bài báo)"),
             ("E3", "E4_tau007", "+ L_cls (τ=0.07)")]
    rows = []
    for a, b, what in chain:
        for ds, _ in DATASETS:
            va = main[(main.exp == a) & (main.dataset == ds)]["mAP@200"]
            vb = main[(main.exp == b) & (main.dataset == ds)]["mAP@200"]
            if len(va) and len(vb):
                rows.append({"bước": f"{a} → {b}", "thay đổi": what, "dataset": ds,
                             "trước": float(va.iloc[0]), "sau": float(vb.iloc[0]),
                             "Δ": float(vb.iloc[0] - va.iloc[0]),
                             "×": float(vb.iloc[0] / va.iloc[0]) if va.iloc[0] else float("nan")})
    return pd.DataFrame(rows)


def query_time_ms(sk, ph, n_q=1000, k=200, repeats=3):
    """CPU brute-force search (dot product + top-k) per query, same machine for every method."""
    q = sk[:n_q]
    best = 1e9
    for _ in range(repeats):
        t = time.perf_counter()
        s = q @ ph.T
        np.argpartition(-s, k, axis=1)[:, :k]
        best = min(best, time.perf_counter() - t)
    return 1000 * best / len(q)


def cost_table(runs, feat_dir):
    rows = []
    for eid, run in runs.items():
        if eid == "E2-text":
            continue
        m, h = run["metrics"], run["history"]
        r = m["results"].get("sketchy_test", {})
        t = r.get("timing", {})
        n_ph = r.get("n_photos")
        row = {"exp": eid, "method": run["label"]}
        if eid == "E1":
            k = m["config"].get("k_words", 1000)
            dim = 5 * k  # BoVW with 1x1 + 2x2 spatial pyramid (5 cells) -> 5000-D
            row.update({"dim": dim, "tham số học": f"codebook K={k} (k-means)",
                        "train": "k-means, CPU", "GPU giờ": 0.0, "epoch chọn": "",
                        "encode ms/ảnh": None,
                        "index MB": n_ph * dim * 4 / 1e6 if n_ph else None,
                        "query ms (Kaggle)": 1000 * r["sim_time_sec"] / r["n_sketches"] if r.get("sim_time_sec") else None})
        else:
            dim = 512
            trained = h is not None
            row.update({"dim": dim,
                        "tham số học": f"{m.get('trainable_params', 0):,}" if trained else "0",
                        "train": "60 epoch, T4" if trained else "không",
                        "GPU giờ": round(sum(e["train_sec"] for e in h["history"]) / 3600, 2) if trained else 0.0,
                        "epoch chọn": m.get("best_epoch", "") if trained else "",
                        "encode ms/ảnh": t.get("encode_ms_per_image") or t.get("encode_ms_per_sketch"),
                        "index MB": n_ph * dim * 2 / 1e6 if n_ph else None,
                        "query ms (Kaggle)": t.get("query_ms_per_sketch")})
        f = load_feats(feat_dir, run["folder"], "sketchy_test")
        row["query ms (CPU, numpy)"] = query_time_ms(f["sketch"][0], f["photo"][0]) if f else None
        rows.append(row)
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- feature analyses
def recompute(f, chunk=2000):
    """Recompute metrics from saved features (chunked; weighted mean over chunks)."""
    sk, sk_df = f["sketch"]
    ph, ph_df = f["photo"]
    ql, gl = sk_df.category.to_numpy(), ph_df.category.to_numpy()
    acc, n = {}, 0
    for s in range(0, len(sk), chunk):
        r = evaluate_retrieval(sk[s:s + chunk] @ ph.T, ql[s:s + chunk], gl)
        w = len(ql[s:s + chunk])
        for k, v in r.items():
            acc[k] = acc.get(k, 0.0) + v * w
        n += w
    return {k: v / n for k, v in acc.items()}


def modality_gap(f, n=3000, seed=0):
    """Mean cosine: sketch-photo same / different class, and sketch-sketch different class."""
    sk, sk_df = f["sketch"]
    ph, ph_df = f["photo"]
    rng = np.random.default_rng(seed)
    i = rng.choice(len(sk), min(n, len(sk)), replace=False)
    j = rng.choice(len(ph), min(n, len(ph)), replace=False)
    ql, gl = sk_df.category.to_numpy()[i], ph_df.category.to_numpy()[j]
    sp = sk[i] @ ph[j].T
    same = ql[:, None] == gl[None, :]
    ss = sk[i] @ sk[i].T
    diff_ss = (ql[:, None] != ql[None, :])
    return {"cos sketch-photo cùng lớp": float(sp[same].mean()),
            "cos sketch-photo khác lớp": float(sp[~same].mean()),
            "khoảng cách (cùng - khác)": float(sp[same].mean() - sp[~same].mean()),
            "cos sketch-sketch khác lớp": float(ss[diff_ss].mean())}


def error_analysis(f, top=10, chunk=2000):
    """Top-10 label confusion and per-query AP@200 for one model on Sketchy test."""
    sk, sk_df = f["sketch"]
    ph, ph_df = f["photo"]
    ql, gl = sk_df.category.to_numpy(), ph_df.category.to_numpy()
    classes = sorted(set(ql))
    ci = {c: k for k, c in enumerate(classes)}
    conf = np.zeros((len(classes), len(classes)))
    n_rel = {c: int((gl == c).sum()) for c in classes}
    tops, aps = [], []
    for s in range(0, len(sk), chunk):
        sim = sk[s:s + chunk] @ ph.T
        idx = np.argsort(-sim, axis=1)[:, :200]
        for r, q in enumerate(range(s, min(s + chunk, len(sk)))):
            lab = gl[idx[r]]
            rel = lab == ql[q]
            hits = np.cumsum(rel)
            aps.append(float((hits / np.arange(1, 201) * rel).sum() / min(n_rel[ql[q]], 200)))
            tops.append(idx[r, :top])
            for c in lab[:top]:
                if c in ci:
                    conf[ci[ql[q]], ci[c]] += 1
    conf /= conf.sum(1, keepdims=True)
    return classes, conf, np.array(aps), np.array(tops)


# ----------------------------------------------------------------------------- figures
def setup_mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
        "xtick.color": INK2, "ytick.color": INK2, "axes.titlecolor": INK, "axes.titlesize": 12,
        "axes.titleweight": "bold", "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
        "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False,
        "legend.frameon": False, "figure.dpi": 110, "savefig.dpi": 160, "savefig.bbox": "tight",
        "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb"})
    return plt


def fig_main(plt, main, out):
    exps = list(dict.fromkeys(main.exp))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), sharey=True)
    for ax, (ds, title) in zip(axes, DATASETS):
        d = main[main.dataset == ds].set_index("exp")
        x = np.arange(len(exps))
        vals = [d.loc[e, "mAP@200"] if e in d.index else np.nan for e in exps]
        bars = ax.bar(x, vals, width=0.62, color=[COLORS[e] for e in exps], edgecolor="#fcfcfb", linewidth=2)
        for b, v in zip(bars, vals):
            if not np.isnan(v):
                ax.text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v:.3f}", ha="center", fontsize=9, color=INK)
        ax.set_xticks(x, [e.replace("_tau007", "\nτ=0.07") for e in exps])
        ax.set_title(title, loc="left")
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("mAP@200 (chuẩn hoá min(R,200))")
    axes[0].set_ylim(0, 1)
    fig.suptitle("E5 · So sánh mAP@200 trên tập test", x=0.01, ha="left", fontweight="bold", color=INK)
    fig.savefig(out / "fig1_main_map200.png")
    plt.close(fig)


def fig_curves(plt, runs, out):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    for eid in TRAINED:
        if eid not in runs or not runs[eid]["history"]:
            continue
        h = runs[eid]["history"]["history"]
        ep = [r["epoch"] for r in h]
        val = [r["val"]["mAP@200"] for r in h]
        c = COLORS[eid]
        axes[0].plot(ep, val, color=c, lw=2, label=runs[eid]["label"])
        b = runs[eid]["history"]["best_epoch"]
        axes[0].plot([b], [val[b - 1]], "o", ms=8, color=c, mec="#fcfcfb", mew=2)
        off = {"E3": (8, -16), "E4": (-30, 10), "E4_tau007": (4, 7)}.get(eid, (4, 6))
        axes[0].annotate(f"ep {b}: {val[b - 1]:.3f}", (b, val[b - 1]), xytext=off,
                         textcoords="offset points", fontsize=8.5, color=INK2)
        axes[1].plot(ep, [r["l_tri"] for r in h], color=c, lw=2, label=runs[eid]["label"])
    axes[0].set_title("mAP@200 trên tập val (10 lớp) theo epoch", loc="left")
    axes[0].set_xlabel("epoch")
    axes[0].legend(loc="lower right")
    axes[1].set_title("Triplet loss L_tri khi train", loc="left")
    axes[1].set_xlabel("epoch")
    axes[1].legend(loc="upper right")
    fig.savefig(out / "fig2_val_curves.png")
    plt.close(fig)


def fig_per_class(plt, pc, show, out, ds, title, fname):
    d = pc[(pc.dataset == ds)].pivot(index="class", columns="exp", values="mAP@200")
    show = [e for e in show if e in d.columns]
    order = d[show[-1]].sort_values().index
    d = d.loc[order, show]
    fig, ax = plt.subplots(figsize=(10, 0.36 * len(d) + 1.4))
    y = np.arange(len(d))
    h = 0.8 / len(show)
    for k, e in enumerate(show):
        ax.barh(y + (k - (len(show) - 1) / 2) * h, d[e], height=h * 0.9, color=COLORS[e], label=e)
    ax.set_yticks(y, d.index)
    ax.set_xlim(0, 1)
    ax.set_xlabel("mAP@200")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right", ncol=len(show))
    ax.set_title(title, loc="left")
    fig.savefig(out / fname)
    plt.close(fig)


def fig_confusion(plt, classes, conf, model, out):
    fig, ax = plt.subplots(figsize=(8.6, 7.6))
    im = ax.imshow(conf, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(classes)), classes, rotation=90)
    ax.set_yticks(range(len(classes)), classes)
    ax.grid(False)
    for i in range(len(classes)):
        for j in range(len(classes)):
            if conf[i, j] >= 0.08:
                ax.text(j, i, f"{conf[i, j]:.2f}"[1:], ha="center", va="center", fontsize=6.5,
                        color="#ffffff" if conf[i, j] > 0.5 else INK)
    ax.set_xlabel("lớp của ảnh trong top-10")
    ax.set_ylabel("lớp của sketch truy vấn")
    ax.set_title(f"Nhầm lẫn trong top-10 · {model} · Sketchy test", loc="left")
    fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02, label="tỉ lệ ảnh trong top-10")
    fig.savefig(out / "fig4_confusion_top10.png")
    plt.close(fig)


def fig_gap(plt, gap, out):
    d = gap.set_index("exp")
    exps = list(d.index)
    fig, ax = plt.subplots(figsize=(8, 3.8))
    x = np.arange(len(exps))
    w = 0.26
    cols = ["cos sketch-photo cùng lớp", "cos sketch-photo khác lớp", "cos sketch-sketch khác lớp"]
    shades = ["#2a78d6", "#9cc3f0", "#52514e"]
    for k, (c, s) in enumerate(zip(cols, shades)):
        ax.bar(x + (k - 1) * w, d[c], width=w * 0.92, color=s, label=c)
    ax.set_xticks(x, exps)
    ax.set_ylabel("cosine trung bình")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3, fontsize=8.5)
    ax.set_title("Khoảng cách miền sketch-photo (Sketchy test)", loc="left")
    fig.savefig(out / "fig5_modality_gap.png")
    plt.close(fig)


def fig_examples(plt, f, aps, tops, roots, model, out, n=4):
    """Best / worst queries with their top-10 (needs the images)."""
    from PIL import Image
    sk_df, ph_df = f["sketch"][1], f["photo"][1]
    split = pd.read_csv(ROOT / "data/splits/sketchy_zero_shot_splits.csv").set_index("item_id")["filepath"]

    def path(item, root):
        p = os.path.join(root, split[item])
        alt = os.path.splitext(p)[0] + ".jpg"
        return p if os.path.exists(p) else alt

    order = np.argsort(aps)
    picks = [("tệ nhất", q) for q in order[:n]] + [("tốt nhất", q) for q in order[::-1][:n]]
    fig, axes = plt.subplots(len(picks), 11, figsize=(16, 1.6 * len(picks)))
    for row, (tag, q) in enumerate(picks):
        qlab = sk_df.category.iloc[q]
        axes[row, 0].imshow(Image.open(path(sk_df.item_id.iloc[q], roots[0])).convert("RGB"))
        axes[row, 0].set_title(f"{tag}: {qlab}\nAP@200={aps[q]:.2f}", fontsize=7.5)
        for k, g in enumerate(tops[q]):
            ax = axes[row, k + 1]
            ax.imshow(Image.open(path(ph_df.item_id.iloc[g], roots[1])).convert("RGB"))
            ok = ph_df.category.iloc[g] == qlab
            ax.set_title(("✓ " if ok else "✗ ") + ph_df.category.iloc[g], fontsize=7,
                         color="#008300" if ok else "#d03b3b")
    for ax in axes.ravel():
        ax.axis("off")
    fig.suptitle(f"Ví dụ truy vấn · {model} · Sketchy test", x=0.01, ha="left", fontweight="bold")
    fig.savefig(out / "fig6_examples.png")
    plt.close(fig)


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results_dir", default=str(ROOT / "results"))
    ap.add_argument("--feat_dir", default=str(ROOT / "features"))
    ap.add_argument("--out_dir", default=str(ROOT / "results/E5"))
    ap.add_argument("--model", default="auto", help="model for error analysis; auto = best val mAP@200")
    ap.add_argument("--skip_verify", action="store_true", help="do not recompute metrics from features")
    ap.add_argument("--sketchy_root", default="", help="raw Sketchy root (sketches) for example grids")
    ap.add_argument("--sketchy_photo_root", default="", help="Sketchy photo root (cache ok) for example grids")
    args = ap.parse_args()

    res_dir, feat_dir, out = Path(args.results_dir), Path(args.feat_dir), Path(args.out_dir)
    figs = out / "figures"
    figs.mkdir(parents=True, exist_ok=True)
    plt = setup_mpl()
    runs = load_runs(res_dir)
    print("experiments:", list(runs))
    summary = {"experiments": {e: {"label": r["label"], "desc": r["desc"],
                                   "git_commit": r["metrics"].get("git_commit")} for e, r in runs.items()}}

    # 1) main accuracy table + ablation chain
    main_df = main_table(runs)
    main_df.to_csv(out / "main_table.csv", index=False)
    abl = ablation_table(main_df)
    abl.to_csv(out / "ablation.csv", index=False)
    fig_main(plt, main_df, figs)

    # 2) per-class
    pc_rows = []
    for eid, run in runs.items():
        if run["block"] != "visual":
            continue
        for ds, _ in DATASETS:
            for c, v in per_class(run["metrics"], ds).items():
                pc_rows.append({"exp": eid, "dataset": ds, "class": c, "mAP@200": v.get("mAP@200"),
                                "mAP": v.get("mAP"), "P@10": v.get("P@10")})
    pc = pd.DataFrame(pc_rows)
    pc.to_csv(out / "per_class.csv", index=False)
    show = [e for e in ["E1", "E2", "E3", "E4", "E4_tau007"] if e in runs]
    fig_per_class(plt, pc, show, figs, "sketchy_test", "mAP@200 theo lớp · Sketchy test (sắp theo mô hình cuối)",
                  "fig3_per_class_sketchy.png")
    fig_per_class(plt, pc, show, figs, "flickr15k_test", "mAP@200 theo lớp · Flickr15K",
                  "fig3b_per_class_flickr.png")

    # 3) training curves
    fig_curves(plt, runs, figs)
    train_rows = []
    for eid in TRAINED:
        if eid in runs and runs[eid]["history"]:
            h = runs[eid]["history"]
            last = h["history"][-1]
            best = h["history"][h["best_epoch"] - 1]
            train_rows.append({"exp": eid, "epoch tốt nhất": h["best_epoch"],
                               "val mAP@200 tốt nhất": best["val"]["mAP@200"],
                               "val mAP@200 epoch 60": last["val"]["mAP@200"],
                               "giảm sau đỉnh": best["val"]["mAP@200"] - last["val"]["mAP@200"],
                               "L_tri epoch 60": last["l_tri"], "L_cls epoch 60": last["l_cls"]})
    train_df = pd.DataFrame(train_rows)
    train_df.to_csv(out / "training.csv", index=False)

    # 4) cost
    cost = cost_table(runs, feat_dir)
    cost.to_csv(out / "cost.csv", index=False)

    # 5) feature-based checks: recomputed metrics + modality gap
    verify, gaps = [], []
    for eid, run in runs.items():
        if run["block"] != "visual" or eid == "E1":
            continue
        for ds, _ in DATASETS:
            f = load_feats(feat_dir, run["folder"], ds)
            if f is None:
                continue
            if ds == "sketchy_test":
                gaps.append({"exp": eid, **modality_gap(f)})
            if not args.skip_verify:
                rec = recompute(f)
                ref = run["metrics"]["results"][ds][run["block"]]
                diff = max(abs(rec[k] - ref[k]) for k in METRICS if k in ref)
                verify.append({"exp": eid, "dataset": ds, "mAP@200 (json)": ref["mAP@200"],
                               "mAP@200 (tính lại)": rec["mAP@200"], "sai khác lớn nhất": diff,
                               "khớp": "có" if diff < 2e-3 else "KHÔNG"})
                print(f"  verify {eid} {ds}: max |diff| = {diff:.5f}")
    gap_df = pd.DataFrame(gaps)
    gap_df.to_csv(out / "modality_gap.csv", index=False)
    if len(gap_df):
        fig_gap(plt, gap_df, figs)
    verify_df = pd.DataFrame(verify)
    verify_df.to_csv(out / "verify.csv", index=False)

    # 6) error analysis for the model selected on val
    cands = {e: runs[e]["history"]["best_val_mAP@200"] for e in TRAINED if e in runs and runs[e]["history"]}
    model = max(cands, key=cands.get) if args.model == "auto" and cands else args.model
    err = {}
    f = load_feats(feat_dir, runs[model]["folder"], "sketchy_test") if model in runs else None
    if f is not None:
        classes, conf, aps, tops = error_analysis(f)
        fig_confusion(plt, classes, conf, model, figs)
        pairs = [(classes[i], classes[j], conf[i, j]) for i in range(len(classes))
                 for j in range(len(classes)) if i != j]
        pairs = sorted(pairs, key=lambda t: -t[2])[:12]
        conf_df = pd.DataFrame(pairs, columns=["sketch lớp", "nhầm sang", "tỉ lệ trong top-10"])
        conf_df.to_csv(out / "top_confusions.csv", index=False)
        sk_df, ph_df = f["sketch"][1], f["photo"][1]
        worst = np.argsort(aps)[:30]
        pd.DataFrame({"query": sk_df.item_id.iloc[worst].values, "class": sk_df.category.iloc[worst].values,
                      "AP@200": aps[worst],
                      "top10_classes": ["|".join(ph_df.category.iloc[t].values) for t in tops[worst]],
                      "top10_items": ["|".join(ph_df.item_id.iloc[t].values) for t in tops[worst]]}
                     ).to_csv(out / "worst_queries.csv", index=False)
        err = {"model": model, "selected_by": "val mAP@200" if args.model == "auto" else "--model",
               "val_mAP@200": cands, "queries_AP@200_zero": int((aps == 0).sum()),
               "queries_AP@200_ge_0.9": int((aps >= 0.9).sum()), "n_queries": int(len(aps))}
        if args.sketchy_root and args.sketchy_photo_root:
            fig_examples(plt, f, aps, tops, (args.sketchy_root, args.sketchy_photo_root), model, figs)
    else:
        conf_df = pd.DataFrame()

    # 7) report
    summary.update({"error_analysis": err})
    json.dump(summary, open(out / "summary.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    wide = main_df.pivot(index="exp", columns="dataset", values="mAP@200")
    md = ["# E5 · So sánh tổng hợp và chi phí", "",
          "Sinh tự động bởi `scripts/run_e5_summary.py` từ `results/*/metrics.json`, "
          "`history.json` và `features/`. Mọi số trên tập test; epoch chọn theo tập val 10 lớp.", "",
          "## 1. Độ chính xác", ""]
    for ds, title in DATASETS:
        d = main_df[main_df.dataset == ds][["exp", "method"] + METRICS]
        md += [f"### {title}", "", md_table(d), ""]
    md += ["mAP@200 = chuẩn hoá theo min(R, 200); `mAP@200_topk_hit` = chuẩn hoá theo số ảnh đúng "
           "trong top-200 (cách nhiều code ZS-SBIR, có thể là cách bài báo dùng).", "",
           "## 2. Ablation (mAP@200)", "", md_table(abl), "",
           "## 3. Huấn luyện", "", md_table(train_df), "",
           "## 4. Chi phí", "", md_table(cost, 2), "",
           "Index = gallery Sketchy test (10.453 ảnh), float16 cho CLIP, float32 cho BoVW. "
           "`query ms (CPU, numpy)` đo trên cùng một máy cho mọi phương pháp có features.", ""]
    if len(gap_df):
        md += ["## 5. Khoảng cách miền (Sketchy test)", "", md_table(gap_df), ""]
    if err:
        md += [f"## 6. Phân tích lỗi · {model} (chọn theo val mAP@200)", "",
               f"- {err['queries_AP@200_zero']} / {err['n_queries']} truy vấn có AP@200 = 0; "
               f"{err['queries_AP@200_ge_0.9']} truy vấn có AP@200 ≥ 0,9.", "",
               "Các cặp nhầm nhiều nhất (tỉ lệ ảnh trong top-10):", "", md_table(conf_df), ""]
    if len(verify_df):
        md += ["## 7. Kiểm tra lại số liệu từ features", "", md_table(verify_df, 4), ""]
    md += ["## Hình", ""] + [f"- `figures/{p.name}`" for p in sorted(figs.glob("*.png"))]
    (out / "E5_report.md").write_text("\n".join(md), encoding="utf-8")
    print(wide.round(3).to_string())
    print(f"-> {out}")


if __name__ == "__main__":
    main()
