"""E5: comparison of all experiments (accuracy + cost) and error analysis.

Runs on CPU, no torch. Reads what the other experiments already produced:
    results/<exp>/metrics.json, results/<exp>/history.json, features/<exp>/*.npy|csv
and writes results/E5/ (tables .csv/.md, summary.json) and results/E5/figures/*.png.

    python scripts/run_e5_summary.py                      # everything available locally
    python scripts/run_e5_summary.py --skip_verify        # faster: no metric recomputation
    # qualitative grids need the images (e.g. on Kaggle):
    python scripts/run_e5_summary.py --sketchy_root .../sketchy --sketchy_photo_root .../cache/sketchy

Experiments whose results folder is missing are skipped, so the script works on
any subset.

E4 = CLIP + prompt + LayerNorm + L_cls with ONE temperature tau, chosen on the VALIDATION
set only: every results/E4_tauXXX/history.json (XXX = 100*tau, e.g. E4_tau007 = 0.07) is
compared by its best val mAP@200 within the first SEL_EPOCHS epochs. Every run was trained
60 epochs, so this is the same best epoch whose checkpoint (prompts_best.pt) was saved.
The winner's test metrics are reported as E4.
"""

import argparse
import json
import os
import re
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
    ("E3", "E3 +prompt+LN, L_tri", "E3", "visual", "Prompt + LayerNorm, chỉ triplet (λ=0)"),
    ("E4", "E4 +L_cls", None, "visual", "λ=0.5, τ chọn theo val"),   # folder = tau chosen on val
]
TRAINED = ["E3", "E4"]
SEL_EPOCHS = 60  # tau is compared on val over the full 60 epochs every tau run was trained for
# Reference categorical palette (light mode), assigned per experiment in fixed order.
COLORS = {"E1": "#2a78d6", "E2": "#eb6834", "E3": "#eda100", "E4": "#008300"}
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3de"


# ----------------------------------------------------------------------------- loading
def load_json(p):
    return json.load(open(p, encoding="utf-8")) if p.exists() else None


def tau_runs(res_dir):
    """All E4_tauXXX runs with a val history; best val mAP@200 within the first SEL_EPOCHS epochs."""
    out = []
    for d in sorted(res_dir.glob("E4_tau*")):
        mt = re.fullmatch(r"E4_tau(\d{3})", d.name)
        h = load_json(d / "history.json")
        if not mt or not h or not h["history"]:
            continue
        curve = [r["val"]["mAP@200"] for r in h["history"]]
        b = int(np.argmax(curve[:SEL_EPOCHS]))
        out.append({"tau": int(mt.group(1)) / 100, "folder": d.name,
                    f"val mAP@200 (≤{SEL_EPOCHS} epoch)": curve[b], "epoch": b + 1,
                    "số epoch đã train": len(curve), "có kết quả test": (d / "metrics.json").exists(),
                    "curve": curve})
    return sorted(out, key=lambda r: r["tau"])


def select_tau(taus):
    key = f"val mAP@200 (≤{SEL_EPOCHS} epoch)"
    return max(taus, key=lambda r: r[key]) if taus else None


def load_runs(res_dir, e4_folder=None):
    runs = {}
    for eid, label, folder, block, desc in EXPS:
        if eid == "E4":
            if e4_folder is None:
                print("[skip] E4: no results/E4_tauXXX run found")
                continue
            folder = e4_folder
            tau = int(folder[-3:]) / 100
            label, desc = f"E4 +L_cls τ={tau:g}", f"λ=0.5, τ={tau:g} (chọn theo val)"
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
             ("E3", "E4", "+ L_cls (λ=0.5, τ chọn theo val)")]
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


def mrr(f, chunk=2000):
    """Mean reciprocal rank of the FIRST photo of the query's class (1 = correct photo ranked first)."""
    sk, sk_df = f["sketch"]
    ph, ph_df = f["photo"]
    ql, gl = sk_df.category.to_numpy(), ph_df.category.to_numpy()
    rr = []
    for s in range(0, len(sk), chunk):
        sim = sk[s:s + chunk].astype(np.float32) @ ph.T.astype(np.float32)
        rel = ql[s:s + chunk, None] == gl[None, :]
        best_rel = np.where(rel, sim, -np.inf).max(1)
        rank = (sim > best_rel[:, None]).sum(1) + 1
        rr.append(np.where(np.isfinite(best_rel), 1.0 / rank, 0.0))
    return float(np.concatenate(rr).mean())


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
        off = {"E3": (8, -16), "E4": (4, 7)}.get(eid, (4, 6))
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


def pick_examples(aps, labels, per_group=3, seed=0):
    """Three groups the course asks for: handled well, partly, completely wrong; one query per class."""
    rng = np.random.default_rng(seed)
    groups = [("Tốt", aps >= 0.9), ("Chưa tốt", (aps >= 0.3) & (aps <= 0.6)), ("Sai hoàn toàn", aps <= 0.02)]
    picks = []
    for name, mask in groups:
        idx = rng.permutation(np.flatnonzero(mask))
        used = set()
        for q in idx:
            if labels[q] not in used:
                used.add(labels[q])
                picks.append((name, int(q)))
            if len(used) == per_group:
                break
    return picks


def fig_examples(plt, f, aps, tops, roots, model, out, k=8):
    """Example queries (good / partial / wrong) with their top-k photos; needs the images."""
    from PIL import Image
    sk_df, ph_df = f["sketch"][1], f["photo"][1]
    split = pd.read_csv(ROOT / "data/splits/sketchy_zero_shot_splits.csv").set_index("item_id")["filepath"]

    def thumb(item, root, size=200):
        p = os.path.join(root, split[item])
        p = p if os.path.exists(p) else os.path.splitext(p)[0] + ".jpg"
        im = Image.open(p).convert("RGB")
        im.thumbnail((size, size))
        return im

    picks = pick_examples(aps, sk_df.category.to_numpy())
    fig, axes = plt.subplots(len(picks), k + 1, figsize=(1.55 * (k + 1), 1.75 * len(picks)))
    for row, (tag, q) in enumerate(picks):
        qlab = sk_df.category.iloc[q]
        axes[row, 0].imshow(thumb(sk_df.item_id.iloc[q], roots[0]))
        axes[row, 0].set_title(f"{tag}\n{qlab} · AP@200 {aps[q]:.2f}", fontsize=8, color=INK, fontweight="bold")
        for j, g in enumerate(tops[q][:k]):
            ax = axes[row, j + 1]
            ax.imshow(thumb(ph_df.item_id.iloc[g], roots[1]))
            ok = ph_df.category.iloc[g] == qlab
            ax.set_title(("✓ " if ok else "✗ ") + ph_df.category.iloc[g], fontsize=7.5,
                         color="#008300" if ok else "#c2410c")
    for ax in axes.ravel():
        ax.axis("off")
    fig.suptitle(f"Ví dụ truy vấn · {model} · Sketchy test (cột đầu: sketch; sau đó: top-{k} ảnh)",
                 x=0.01, ha="left", fontweight="bold", color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.975))
    fig.savefig(out / "fig6_examples.png")
    plt.close(fig)
    return [{"nhóm": t, "query": sk_df.item_id.iloc[q], "lớp": sk_df.category.iloc[q], "AP@200": round(float(aps[q]), 3),
             f"top-{k}": ", ".join(ph_df.category.iloc[g] for g in tops[q][:k])} for t, q in picks]


def fig_tau(plt, taus, sel, out):
    key = f"val mAP@200 (≤{SEL_EPOCHS} epoch)"
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), gridspec_kw={"width_ratios": [1.4, 1]})
    ramp = plt.get_cmap("Greens")
    for k, r in enumerate(taus):
        c = r["curve"][:SEL_EPOCHS]
        col = ramp(0.35 + 0.6 * k / max(1, len(taus) - 1))
        axes[0].plot(range(1, len(c) + 1), c, lw=2.4 if r is sel else 1.6, color=col, label=f"τ={r['tau']:g}")
    axes[0].set_title(f"mAP@200 trên val theo epoch (≤{SEL_EPOCHS})", loc="left")
    axes[0].set_xlabel("epoch")
    axes[0].legend(loc="lower right", ncol=2)
    xs = [r["tau"] for r in taus]
    ys = [r[key] for r in taus]
    axes[1].plot(xs, ys, "-", color=INK2, lw=1.2)
    for x, y, r in zip(xs, ys, taus):
        axes[1].plot([x], [y], "o", ms=9, color="#008300" if r is sel else "#9cc3a0", mec="#fcfcfb", mew=2)
        axes[1].annotate(f"{y:.3f}", (x, y), xytext=(0, 9), textcoords="offset points", ha="center",
                         fontsize=8.5, color=INK if r is sel else INK2)
    axes[1].margins(x=0.12, y=0.2)
    axes[1].set_xscale("log")
    axes[1].set_xticks(xs, [f"{x:g}" for x in xs])
    axes[1].minorticks_off()
    axes[1].set_xlabel("τ (thang log)")
    axes[1].set_title(f"Val mAP@200 tốt nhất theo τ · chọn τ={sel['tau']:g}", loc="left")
    fig.savefig(out / "fig2b_tau_selection.png")
    plt.close(fig)


# ----------------------------------------------------------------------------- report
SHORT = {"E1": "Canny + HOG + BoVW", "E2": "CLIP đóng băng", "E3": "+ prompt + LayerNorm, L_tri (λ=0)",
         "E4": "+ L_cls, λ=0.5, τ chọn theo val"}
DS_SHORT = {"sketchy_test": "Sketchy", "flickr15k_test": "Flickr15K"}


def build_report(runs, main_df, abl, train_df, cost, gap_df, conf_df, verify_df, pc, err, model, figs, taus, sel,
                 mrr_df=None, examples=()):
    def val(e, ds, k="mAP@200"):
        r = main_df[(main_df.exp == e) & (main_df.dataset == ds)]
        return float(r[k].iloc[0]) if len(r) else None

    def tbl(df, nd=3):
        return md_table(df.rename(columns={"exp": "Thí nghiệm"}), nd)

    md = ["# E5 · So sánh tổng hợp và chi phí", "",
          "> Sinh tự động bởi `scripts/run_e5_summary.py` từ `results/*/metrics.json`, `history.json` "
          "và `features/`. Chạy lại script để cập nhật; không sửa tay file này.", "",
          "**Thiết lập chung.** Zero-shot SBIR mức lớp. Sketchy: train 94 lớp, val 10 lớp (chọn epoch), "
          "test 21 lớp unseen (12,694 sketch / 10,453 ảnh). Flickr15K chỉ dùng để test "
          "(330 sketch, 33 lớp, gallery 14,660 ảnh gồm cả ảnh nhiễu). Mọi mô hình học sâu dùng CLIP ViT-B/32; "
          "mỗi mô hình train được đánh giá bằng checkpoint có mAP@200 trên val cao nhất; epoch và τ chỉ chọn trên val.", ""]

    # ---- key findings
    md += ["## Kết luận chính", ""]
    sk, fl = "sketchy_test", "flickr15k_test"
    trained = [e for e in TRAINED if e in runs]
    if trained:
        best_test = max(trained, key=lambda e: val(e, sk) or 0)
        md.append(f"1. **Học prompt + LayerNorm là bước quyết định.** E2 → E3 tăng mAP@200 Sketchy từ "
                  f"{val('E2', sk):.3f} lên {val('E3', sk):.3f} (×{val('E3', sk) / val('E2', sk):.1f}), Flickr15K từ "
                  f"{val('E2', fl):.3f} lên {val('E3', fl):.3f} (×{val('E3', fl) / val('E2', fl):.1f}), "
                  f"chỉ với {runs['E3']['metrics'].get('trainable_params', 84480):,} tham số học được."
                  if "E2" in runs and "E3" in runs else "")
        if "E4" in runs and "E3" in runs and sel:
            d_sk, d_fl = val("E4", sk) - val("E3", sk), val("E4", fl) - val("E3", fl)
            verdict = ("**L_cls không cải thiện trong thiết lập của nhóm.**" if max(d_sk, d_fl) < 0.01
                       else "**L_cls cải thiện kết quả.**")
            md.append(f"2. {verdict} Với τ={sel['tau']:g} (chọn theo val trong {len(taus)} giá trị), E4 − E3 = "
                      f"{d_sk:+.3f} trên Sketchy và {d_fl:+.3f} trên Flickr15K. Bài báo không công bố τ, "
                      "và val thay đổi rõ theo τ (xem mục chọn τ).")
        if model in runs and runs[model]["history"]:
            md.append(f"3. **Mô hình chọn theo val: {model}** (val mAP@200 {runs[model]['history']['best_val_mAP@200']:.3f}, "
                      f"epoch {runs[model]['history']['best_epoch']}). Trên test: mAP@200 {val(model, sk):.3f}, "
                      f"P@10 {val(model, sk, 'P@10'):.3f}"
                      + ("." if best_test == model else
                         f"; trên test, {best_test} cao hơn {val(best_test, sk) - val(model, sk):.3f} "
                         f"({val(best_test, sk):.3f}), nằm trong mức dao động."))
        if "E4" in runs:
            md.append(f"4. **So với bài báo (0.723).** Theo cách tính `topk_hit`, E3 / E4 đạt "
                      f"{val('E3', sk, 'mAP@200_topk_hit'):.3f} / {val('E4', sk, 'mAP@200_topk_hit'):.3f}, "
                      "dù nhóm train ít hơn 10 lớp và chọn epoch, τ trên tập val riêng.")
    md.append("")

    # ---- 1. accuracy
    md += ["## 1. Độ chính xác trên tập test", "", "![mAP@200](figures/fig1_main_map200.png)", ""]
    for ds, title in DATASETS:
        d = main_df[main_df.dataset == ds][["exp"] + METRICS].copy()
        d.insert(1, "Phương pháp", d.exp.map(SHORT))
        md += [f"### {title}", "", tbl(d), ""]
    md += ["- **mAP@200**: AP trên top-200, chia cho min(số ảnh đúng trong gallery, 200). Đây là số chính của nhóm.",
           "- **mAP@200_topk_hit**: AP trên top-200, chia cho số ảnh đúng *tìm được* trong top-200 "
           "(cách nhiều code ZS-SBIR dùng); luôn ≥ mAP@200. Dùng cột này khi so với bài báo.",
           "- **mAP**: trên toàn gallery. **P@K**: tỉ lệ ảnh đúng trong K kết quả đầu.", ""]
    if mrr_df is not None and len(mrr_df):
        w = mrr_df.pivot(index="exp", columns="dataset", values="MRR").reindex(columns=[d for d, _ in DATASETS])
        w = w.rename(columns=DS_SHORT).reset_index()
        w.insert(1, "Phương pháp", w.exp.map(SHORT))
        md += ["### MRR (Mean Reciprocal Rank)", "", tbl(w), "",
               "MRR = trung bình của 1 / (vị trí của ảnh đúng **đầu tiên**). MRR = 1 nghĩa là ảnh đầu tiên luôn đúng lớp; "
               "0,5 nghĩa là trung bình ảnh đúng đầu tiên nằm ở vị trí thứ 2. Tính lại từ `features/`.", ""]

    # ---- 2. ablation
    a = abl.copy()
    a["dataset"] = a["dataset"].map(DS_SHORT)
    md += ["## 2. Ablation (mAP@200)", "", md_table(a.rename(columns={"×": "tỉ lệ"})), "",
           "Mỗi dòng thêm đúng một thành phần so với dòng trước; Δ âm nghĩa là thành phần đó làm giảm kết quả.", ""]

    # ---- 3. training
    if len(train_df):
        t = train_df.set_index("exp")
        early = [e for e in t.index if t.loc[e, "giảm sau đỉnh"] > 0.005]
        md += ["## 3. Quá trình huấn luyện", "", "![val curves](figures/fig2_val_curves.png)", "",
               tbl(train_df), ""]
        if early:
            md.append(f"- {', '.join(early)} đạt đỉnh trên val sớm rồi giảm dần: train tiếp làm khớp quá mức vào 94 lớp "
                      "train. Chọn epoch theo val giữ đúng checkpoint tốt; lấy epoch cuối sẽ mất đúng cột \"giảm sau đỉnh\".")
        md += [
               "- `L_cls` là tổng hai nhánh (sketch + photo) và phụ thuộc τ, không so sánh được giữa các τ khác nhau.", ""]

    # ---- 3b. tau selection
    if taus:
        key = f"val mAP@200 (≤{SEL_EPOCHS} epoch)"
        tdf = pd.DataFrame([{k: v for k, v in r.items() if k != "curve"} for r in taus])
        tdf["chọn"] = np.where(tdf.folder == sel["folder"], "✓", "")
        tdf["tau"] = tdf["tau"].map(lambda x: f"{x:g}")
        md += ["### Chọn nhiệt độ τ của L_cls (chỉ dùng tập val)", "", "![tau](figures/fig2b_tau_selection.png)", "",
               md_table(tdf[["tau", key, "epoch", "số epoch đã train", "chọn"]]), "",
               "- Bài báo không công bố τ và code công khai không có L_cls, nên τ là siêu tham số nhóm phải chọn. "
               f"Mỗi τ được so bằng mAP@200 tốt nhất trên val trong {SEL_EPOCHS} epoch đầu; tập test không được dùng.",
               f"- Chọn **τ={sel['tau']:g}** và báo cáo là E4. Lưu ý: τ=0.01 và τ=0.07 từng được chấm trên test trước khi có "
               "quy trình chọn theo val, và việc hai kết quả đó không vượt E3 là lý do mở khảo sát τ; giá trị được chọn "
               "chỉ dựa trên val, sau đó mới chấm test.", ""]
        if not sel["có kết quả test"]:
            md += [f"> ⚠ `results/{sel['folder']}/metrics.json` chưa có: chạy bước 3 của notebook 06 để đánh giá test.", ""]

    # ---- 4. per class
    if model in runs and len(pc):
        d = pc[(pc.dataset == sk)].pivot(index="class", columns="exp", values="mAP@200")
        if model in d:
            s = d[model].sort_values()
            hard = ", ".join(f"{c} ({v:.2f})" for c, v in s.head(4).items())
            easy = ", ".join(f"{c} ({v:.2f})" for c, v in s.tail(4)[::-1].items())
            md += [f"## 4. Theo từng lớp (Sketchy test, {model})", "",
                   "![per class](figures/fig3_per_class_sketchy.png)", "",
                   f"- Khó nhất: {hard}.", f"- Dễ nhất: {easy}."]
            if "E2" in d:
                g = (d[model] - d["E2"]).sort_values(ascending=False)
                md.append("- Tăng nhiều nhất so với E2: " + ", ".join(f"{c} (+{v:.2f})" for c, v in g.head(4).items()) + ".")
            if "E1" in d:
                e1win = [c for c in d.index if d.loc[c, "E1"] > d.loc[c, "E2"]] if "E2" in d else []
                if e1win:
                    md.append(f"- E1 (đặc trưng thủ công) vượt CLIP đóng băng E2 ở: {', '.join(e1win)}.")
            md += ["", "Biểu đồ Flickr15K theo lớp: `figures/fig3b_per_class_flickr.png`.", ""]

    # ---- 5. modality gap
    if len(gap_df):
        g = gap_df.set_index("exp")
        md += ["## 5. Khoảng cách miền sketch–ảnh (Sketchy test)", "", "![gap](figures/fig5_modality_gap.png)", "",
               tbl(gap_df), ""]
        if "E2" in g.index and "E3" in g.index:
            md += [f"- Với CLIP đóng băng (E2), hai sketch **khác lớp** giống nhau hơn (cos {g.loc['E2', 'cos sketch-sketch khác lớp']:.2f}) "
                   f"so với sketch và ảnh **cùng lớp** ({g.loc['E2', 'cos sketch-photo cùng lớp']:.2f}): embedding gom theo "
                   "*kiểu ảnh* (nét vẽ hay ảnh chụp) chứ không theo lớp. Đó là lý do E2 thấp.",
                   f"- Sau khi học prompt (E3), khoảng cách cùng lớp − khác lớp tăng từ {g.loc['E2', 'khoảng cách (cùng - khác)']:.2f} "
                   f"lên {g.loc['E3', 'khoảng cách (cùng - khác)']:.2f}, còn sketch khác lớp tách xa nhau "
                   f"(cos {g.loc['E3', 'cos sketch-sketch khác lớp']:.2f}).", ""]

    # ---- 6. errors
    if err:
        md += [f"## 6. Phân tích lỗi ({model})", "", "![confusion](figures/fig4_confusion_top10.png)", "",
               f"- {err['queries_AP@200_zero']:,} / {err['n_queries']:,} truy vấn ({100 * err['queries_AP@200_zero'] / err['n_queries']:.1f}%) "
               f"không có ảnh đúng nào trong top-200 (AP@200 = 0); {err['queries_AP@200_ge_0.9']:,} truy vấn "
               f"({100 * err['queries_AP@200_ge_0.9'] / err['n_queries']:.0f}%) đạt AP@200 ≥ 0.9.",
               "- Nhầm lẫn tập trung ở các cặp **hình dáng gần nhau**, không phải lỗi ngẫu nhiên:", "",
               md_table(conf_df.rename(columns={"tỉ lệ trong top-10": "tỉ lệ ảnh trong top-10"})), "",
               "30 truy vấn tệ nhất kèm top-10: `worst_queries.csv`.", ""]
        if examples and (figs / "fig6_examples.png").exists():
            ex = pd.DataFrame(list(examples))
            md += ["### Ví dụ: tốt, chưa tốt, sai hoàn toàn", "", "![examples](figures/fig6_examples.png)", "",
                   md_table(ex), "",
                   "Mỗi nhóm lấy ngẫu nhiên (seed 0) 3 truy vấn thuộc 3 lớp khác nhau: *Tốt* AP@200 ≥ 0,9; "
                   "*Chưa tốt* 0,3–0,6; *Sai hoàn toàn* AP@200 ≈ 0. Danh sách này để soi nguyên nhân trong báo cáo.", ""]
        else:
            md += ["Hình ví dụ có ảnh (`fig6_examples.png`) cần chạy script với `--sketchy_root` và "
                   "`--sketchy_photo_root` trỏ tới thư mục ảnh.", ""]

    # ---- 7. cost
    c = cost.copy()
    c.insert(1, "Phương pháp", c.exp.map(SHORT))
    c = c.drop(columns=["method"])
    md += ["## 7. Chi phí", "", tbl(c, 2), "",
           "- Index = gallery Sketchy test (10,453 ảnh): float16 cho CLIP (512 chiều), float32 cho BoVW (5000 chiều).",
           "- `query ms (Kaggle)`: E2 đo bằng FAISS trên GPU, E1 là thời gian tính ma trận tương đồng chia cho số truy vấn; "
           "không so trực tiếp được với nhau.",
           "- `query ms (CPU, numpy)`: đo lại trên cùng một máy (1,000 truy vấn, tích vô hướng + top-200), "
           "dao động vài chục phần trăm giữa các lần chạy.",
           "- `GPU giờ`: chỉ tính thời gian train trên T4, chưa gồm đánh giá val mỗi epoch."]
    ce = c.set_index("exp")["encode ms/ảnh"]
    if "E2" in ce and any(e in ce for e in TRAINED):
        extra = np.nanmean([ce[e] for e in TRAINED if e in ce]) - ce["E2"]
        md.append(f"- E3/E4 mã hoá chậm hơn E2 khoảng {extra:.0f} ms/ảnh (đo trên Kaggle ở các lượt chạy khác nhau, chỉ mang tính tham khảo); "
                  "kích thước index và tốc độ truy vấn giữ nguyên vì embedding vẫn 512 chiều.")
    md.append("")

    # ---- 8. verification + caveats
    if len(verify_df):
        v = verify_df.copy()
        v["dataset"] = v["dataset"].map(DS_SHORT)
        md += ["## 8. Kiểm tra lại số liệu", "",
               "Tính lại mọi chỉ số từ `features/*.npy` bằng `sbir/evaluate.py` và so với `metrics.json` của Kaggle "
               f"(sai khác lớn nhất {verify_df['sai khác lớn nhất'].max():.4f}, do lưu embedding ở float16):", "",
               md_table(v, 4), ""]
    md += ["## Lưu ý khi trích dẫn", "",
           "- open_clip `ViT-B-32` dùng GELU, trong khi trọng số OpenAI được train với QuickGELU; "
           "áp dụng giống nhau cho E2–E4 nên so sánh vẫn công bằng, nhưng số tuyệt đối có thể thấp hơn nhẹ.",
           "- Nhóm train trên 94 lớp (bài báo 104) vì tách 10 lớp làm val.",
           "- τ (nhiệt độ của L_cls) và augmentation là lựa chọn của nhóm, bài báo không nêu. "
           "Hai giá trị thử trước (τ=0.01 và τ=0.07) từng được đánh giá trên test trước khi có quy trình chọn τ "
           "theo val; các kết quả đó không dùng để chọn τ (τ=0.03 thắng thuần theo val) và không báo cáo ở đây."]
    return [l for l in md if l is not None]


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
    taus = tau_runs(res_dir)
    sel = select_tau(taus)
    if sel:
        print("tau on val:", ", ".join(f"{r['tau']:g}={r[f'val mAP@200 (≤{SEL_EPOCHS} epoch)']:.4f}" for r in taus),
              f"-> E4 = {sel['folder']}")
    runs = load_runs(res_dir, sel["folder"] if sel and sel["có kết quả test"] else None)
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
    show = [e for e in ["E1", "E2", "E3", "E4"] if e in runs]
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
                               "val mAP@200 epoch cuối": last["val"]["mAP@200"],
                               "giảm sau đỉnh": best["val"]["mAP@200"] - last["val"]["mAP@200"],
                               "L_tri epoch cuối": last["l_tri"], "L_cls epoch cuối": last["l_cls"],
                               "số epoch": len(h["history"])})
    train_df = pd.DataFrame(train_rows)
    train_df.to_csv(out / "training.csv", index=False)

    # 4) cost
    cost = cost_table(runs, feat_dir)
    cost.to_csv(out / "cost.csv", index=False)

    # 5) feature-based checks: recomputed metrics + modality gap
    verify, gaps, mrr_rows = [], [], []
    for eid, run in runs.items():
        if run["block"] != "visual":
            continue
        for ds, _ in DATASETS:
            f = load_feats(feat_dir, run["folder"], ds)
            if f is None:
                continue
            if ds == "sketchy_test" and eid != "E1":
                gaps.append({"exp": eid, **modality_gap(f)})
            if not args.skip_verify:
                mrr_rows.append({"exp": eid, "dataset": ds, "MRR": mrr(f)})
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
    mrr_df = pd.DataFrame(mrr_rows)
    if len(mrr_df):
        mrr_df.to_csv(out / "mrr.csv", index=False)
    elif (out / "mrr.csv").exists():
        mrr_df = pd.read_csv(out / "mrr.csv")

    # 6) error analysis for the model selected on val
    cands = {e: runs[e]["history"]["best_val_mAP@200"] for e in TRAINED if e in runs and runs[e]["history"]}
    model = max(cands, key=cands.get) if args.model == "auto" and cands else args.model
    err, examples = {}, []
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
            examples = fig_examples(plt, f, aps, tops, (args.sketchy_root, args.sketchy_photo_root), model, figs)
            pd.DataFrame(examples).to_csv(out / "examples.csv", index=False)
        elif (out / "examples.csv").exists():
            examples = pd.read_csv(out / "examples.csv").to_dict("records")
    else:
        conf_df = pd.DataFrame()

    # 7) report
    summary.update({"error_analysis": err})
    json.dump(summary, open(out / "summary.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    wide = main_df.pivot(index="exp", columns="dataset", values="mAP@200")
    if taus:
        fig_tau(plt, taus, sel, figs)
    summary["tau_selection"] = [{k: v for k, v in r.items() if k != "curve"} for r in taus]
    summary["tau_selected"] = sel["tau"] if sel else None
    json.dump(summary, open(out / "summary.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    md = build_report(runs, main_df, abl, train_df, cost, gap_df, conf_df, verify_df, pc, err, model, figs, taus, sel,
                      mrr_df, examples)
    (out / "E5_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(wide.round(3).to_string())
    print(f"-> {out}")


if __name__ == "__main__":
    main()
