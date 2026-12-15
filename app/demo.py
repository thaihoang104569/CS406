"""Gradio demo for the CS406 SBIR project: draw (or upload) a sketch, get the most similar photos.

Models (paths from results/handoff/manifest.json, built by scripts/build_handoff.py):
    E1  Canny + HOG + BoVW        (needs features/E1 and OpenCV with HOGDescriptor)
    E2  frozen CLIP ViT-B/32
    E3  CLIP + prompt + LayerNorm, triplet loss only
    E4  CLIP + prompt + LayerNorm + L_cls (tau chosen on val)  -> default
Photo collections ("kho ảnh"):
    Sketchy, all 125 classes  (73,002 photos; vectors from scripts/build_demo_gallery.py)
    Sketchy, 21 unseen classes only (10,453 test photos: the zero-shot setting)
    Flickr15K (14,660 photos, 33 shape classes + distractors)
Photo vectors are pre-computed (features/<run>/<collection>_photo.npy), so a query only encodes
the sketch and does one matrix product.

    python app/demo.py --preload
    python app/demo.py --sketchy_photo_root <raw>/sketchy --flickr_photo_root <raw>/Flickr15K
    python app/demo.py ... --share          # public link (Kaggle / Colab)

Photo roots default to data/demogalary/... when present; without photos the demo still
searches and shows class-name tiles.
"""

import argparse
import json
import os
import sys
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont, ImageOps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

MANIFEST = ROOT / "results" / "handoff" / "manifest.json"
DEFAULT_ROOTS = {"sketchy": ROOT / "data/demogalary/sketchy/sketchy",
                 "flickr15k": ROOT / "data/demogalary/flicker/Flickr15K"}
# label -> (collection key, dataset, features file stem)
GALLERIES = {
    "Sketchy · toàn bộ 125 lớp (73.002 ảnh)": ("sketchy_all", "sketchy", "sketchy_all"),
    "Sketchy · chỉ 21 lớp chưa học (10.453 ảnh)": ("sketchy_test", "sketchy", "sketchy_test"),
    "Flickr15K · 33 lớp hình dạng (14.660 ảnh)": ("flickr15k_test", "flickr15k", "flickr15k_test"),
}
SPLIT_CSV = {"sketchy": "data/splits/sketchy_zero_shot_splits.csv", "flickr15k": "data/splits/flickr15k_splits.csv"}
LABELS = {"E1": "E1 · Canny + HOG + BoVW", "E2": "E2 · CLIP giữ nguyên",
          "E3": "E3 · CLIP + prompt (triplet)", "E4": "E4 · CLIP + prompt + L_cls"}
DISTRACTOR = "__distractor__"
ARGS = None


# ----------------------------------------------------------------------------- data
@lru_cache(maxsize=1)
def manifest():
    if not MANIFEST.exists():
        raise SystemExit(f"Missing {MANIFEST}: run `python scripts/build_handoff.py` first.")
    return json.load(open(MANIFEST, encoding="utf-8"))


def model_entry(mid):
    return next(m for m in manifest()["models"] if m["id"] == mid)


def hog_available():
    try:
        import cv2
        return hasattr(cv2, "HOGDescriptor")
    except ImportError:
        return False


def run_dir(mid):
    """features/<run>/ of a model, taken from its test features in the manifest."""
    fe = model_entry(mid)["gallery_features"]["sketchy_test"]
    return ROOT / Path(fe["npy"]["path"]).parent


def available_models():
    out = []
    for m in manifest()["models"]:
        if m["status"] == "FAIL" or not any(fe["ok"] for fe in m["gallery_features"].values()):
            continue
        if m["id"] == "E1" and not hog_available():
            continue
        out.append(m["id"])
    return out


def features_path(mid, stem):
    return run_dir(mid) / f"{stem}_photo.npy"


@lru_cache(maxsize=None)
def split_table(dataset):
    df = pd.read_csv(ROOT / SPLIT_CSV[dataset])
    return df[df.item_type == "photo"].set_index("item_id")[["filepath", "split", "category"]]


@lru_cache(maxsize=1)
def unseen_classes():
    t = split_table("sketchy")
    return frozenset(t[t.split == "test"].category)


_INDEX = {}


def gallery_index(mid, stem):
    """(vectors, items) of one model + collection; only successful loads are cached, so a
    collection that finishes encoding while the demo runs is picked up without a restart."""
    if (mid, stem) not in _INDEX:
        p = features_path(mid, stem)
        if not p.exists() or not p.with_suffix(".csv").exists():
            return None
        feats = np.load(p).astype(np.float32)
        feats /= np.linalg.norm(feats, axis=1, keepdims=True) + 1e-12
        _INDEX[(mid, stem)] = feats, pd.read_csv(p.with_suffix(".csv"))
    return _INDEX[(mid, stem)]


def encoding_progress():
    """Progress of scripts/build_demo_gallery.py, read from its checkpoint file."""
    done = ROOT / "features" / "_demo_work" / "done.json"
    total = int((split_table("sketchy").split != "test").sum())
    if not done.exists():
        return "chưa chạy scripts/build_demo_gallery.py."
    n = min(json.load(open(done)).values())
    return f"đang mã hóa {n:,}/{total:,} ảnh train + val ({100 * n / total:.0f}%)."


def photo_root(dataset):
    return ARGS.sketchy_photo_root if dataset == "sketchy" else ARGS.flickr_photo_root


def resolve_photo(dataset, item_id):
    root = photo_root(dataset)
    if not root:
        return None
    try:
        rel = split_table(dataset).at[item_id, "filepath"]
    except KeyError:
        return None
    p = os.path.join(root, rel)
    if os.path.exists(p):
        return p
    alt = os.path.splitext(p)[0] + ".jpg"
    return alt if os.path.exists(alt) else None


# ----------------------------------------------------------------------------- encoders
@lru_cache(maxsize=1)
def clip_base():
    import open_clip
    model, _, preprocess = open_clip.create_model_and_transforms("ViT-B-32", pretrained="openai")
    model.eval()
    return model, open_clip.get_tokenizer("ViT-B-32"), preprocess


@lru_cache(maxsize=2)
def prompted(mid):
    import torch
    from sbir.deep.prompt_clip import PromptedCLIP
    base, tok, _ = clip_base()
    ckpt = ROOT / model_entry(mid)["encoder"]["weights"][0]
    state = torch.load(ckpt, map_location="cpu", weights_only=False)["prompts"]
    model = PromptedCLIP(base, tok, num_prompts=state["num_prompts"], deep=state["deep"],
                         tune_layernorm=state.get("tune_layernorm", True))
    model.load_prompt_state_dict(state)
    model.eval()
    if model.tune_layernorm:
        del model.visual_photo  # the demo only encodes sketches; photos are pre-computed
        model.train = lambda mode=True: model  # keep eval mode; nothing here trains
    return model


@lru_cache(maxsize=1)
def e1_codebook():
    from sbir.traditional.bovw import VisualCodebook
    return VisualCodebook.load(ROOT / model_entry("E1")["encoder"]["weights"][0])


def encode(mid, img):
    """img: RGB PIL (white background, dark strokes) -> L2-normalised query vector."""
    if mid == "E1":
        import cv2
        from sbir.traditional.features import extract_dense_hog
        from sbir.traditional.preprocess import preprocess_sketch
        edges = preprocess_sketch(cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR), target_size=256)
        desc, pos = extract_dense_hog(edges)
        v = np.asarray(e1_codebook().compute_spatial_pyramid(desc, pos, img_size=256, levels=[1, 2],
                                                             apply_idf=True), dtype=np.float32)
        return v / (np.linalg.norm(v) + 1e-12)
    import torch
    _, _, preprocess = clip_base()
    x = preprocess(img).unsqueeze(0)
    with torch.no_grad():
        f = clip_base()[0].encode_image(x) if mid == "E2" else prompted(mid).encode_sketch(x)
    f = f.float().numpy()[0]
    return f / (np.linalg.norm(f) + 1e-12)


# ----------------------------------------------------------------------------- query preprocessing
def crop_to_strokes(img, size=512, pad=0.10):
    """Tight square crop around the strokes on white: dataset sketches fill the frame like this."""
    g = np.array(img.convert("L"))
    ys, xs = np.where(g < 200)
    if len(xs) < 10:
        return None
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    side = int(max(x1 - x0, y1 - y0) * (1 + 2 * pad)) + 1
    cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
    canvas = Image.new("RGB", (side, side), "white")
    canvas.paste(img.convert("RGB"), (side // 2 - cx, side // 2 - cy))
    return canvas.resize((size, size), Image.LANCZOS)


def from_sketchpad(value):
    if value is None:
        return None
    comp = value.get("composite") if isinstance(value, dict) else value
    if comp is None:
        return None
    comp = comp if isinstance(comp, Image.Image) else Image.fromarray(np.asarray(comp))
    comp = comp.convert("RGBA")
    white = Image.new("RGBA", comp.size, (255, 255, 255, 255))
    return Image.alpha_composite(white, comp).convert("RGB")


def from_upload(img, paper):
    if img is None:
        return None
    img = ImageOps.exif_transpose(img).convert("RGB")
    if paper:
        import cv2
        from sbir.traditional.preprocess import preprocess_paper_sketch
        clean = preprocess_paper_sketch(cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR), target_size=512)
        return Image.fromarray(clean).convert("RGB")
    return img


def get_query(tab, pad_value, upload, paper):
    raw = from_upload(upload, paper) if tab == "upload" else from_sketchpad(pad_value)
    return None if raw is None else crop_to_strokes(raw)


# ----------------------------------------------------------------------------- search
def tile(text, sub):
    im = Image.new("RGB", (256, 256), (241, 239, 232))
    d = ImageDraw.Draw(im)
    try:
        font, small = ImageFont.truetype("arial.ttf", 34), ImageFont.truetype("arial.ttf", 22)
    except OSError:
        font = small = ImageFont.load_default()
    d.text((128, 112), text, fill=(68, 68, 65), font=font, anchor="mm")
    d.text((128, 156), sub, fill=(136, 135, 128), font=small, anchor="mm")
    return im


def nice(cat):
    return "ảnh nhiễu" if cat == DISTRACTOR else cat.replace("_", " ")


def search(mid, gallery_label, query, k):
    key, dataset, stem = GALLERIES[gallery_label]
    if mid == "E1" and key == "sketchy_all":
        raise ValueError("E1 chỉ có vector cho kho 21 lớp chưa học và Flickr15K. Hãy chọn một trong hai kho đó.")
    idx = gallery_index(mid, stem)
    if idx is None:
        if key == "sketchy_all":
            raise ValueError(f"Kho 125 lớp chưa sẵn sàng: {encoding_progress()} "
                             "Trong lúc chờ, hãy chọn kho “21 lớp chưa học” hoặc Flickr15K.")
        raise ValueError(f"Chưa có vector của {mid} cho kho này.")
    feats, items = idx
    t0 = time.perf_counter()
    q = encode(mid, query)
    t1 = time.perf_counter()
    scores = feats @ q
    k = min(k, len(scores) - 1)
    top = np.argpartition(-scores, k)[:k]
    top = top[np.argsort(-scores[top])]
    t2 = time.perf_counter()
    unseen = unseen_classes() if key == "sketchy_all" else frozenset()
    out = []
    for r, i in enumerate(top, 1):
        item, cat = items.item_id.iloc[i], items.category.iloc[i]
        tag = " · lớp chưa học" if cat in unseen else ""
        p = resolve_photo(dataset, item)
        out.append((p if p else tile(nice(cat), f"#{r}"), f"#{r} · {nice(cat)}{tag} · {scores[i]:.3f}"))
    cats = [items.category.iloc[i] for i in top]
    return out, cats, (t1 - t0) * 1000, (t2 - t1) * 1000, len(scores)


def summarize(mid, cats, enc_ms, srch_ms, n):
    vc = pd.Series([c for c in cats if c != DISTRACTOR]).value_counts()
    head = f"**{nice(vc.index[0])}** chiếm {vc.iloc[0]}/{len(cats)} kết quả" if len(vc) else "không có lớp nổi bật"
    others = ", ".join(f"{nice(c)} ({n_})" for c, n_ in vc.iloc[1:4].items())
    return (f"{LABELS[mid]} · {head}" + (f"; tiếp theo: {others}" if others else "") +
            f"  \nMã hoá sketch {enc_ms:.0f} ms · so với {n:,} ảnh {srch_ms:.1f} ms")


def run_one(tab, pad_value, upload, paper, model_label, gallery_label, k):
    q = get_query(tab, pad_value, upload, paper)
    if q is None:
        return None, [], "Hãy vẽ một hình (hoặc tải ảnh) trước khi tìm."
    mid = model_label.split(" ")[0]
    try:
        res, cats, e, s, n = search(mid, gallery_label, q, int(k))
    except ValueError as ex:
        return q, [], f"⚠ {ex}"
    return q, res, summarize(mid, cats, e, s, n)


def run_compare(tab, pad_value, upload, paper, gallery_label):
    q = get_query(tab, pad_value, upload, paper)
    outs = []
    for mid in LABELS:
        if mid not in available_models():
            outs += [[], ""]
            continue
        if q is None:
            outs += [[], f"**{LABELS[mid]}** · hãy vẽ một hình trước."]
            continue
        try:
            res, cats, *_ = search(mid, gallery_label, q, 5)
        except ValueError as ex:
            outs += [[], f"**{LABELS[mid]}** · {ex}"]
            continue
        vc = pd.Series(cats).value_counts()
        outs += [res, f"**{LABELS[mid]}** · lớp nhiều nhất: {nice(vc.index[0])} ({vc.iloc[0]}/5)"]
    return [q] + outs


# ----------------------------------------------------------------------------- UI
def examples():
    d = ROOT / "data" / "e6" / "canvas"
    return [[str(p)] for p in sorted(d.glob("*.png"))] if d.exists() else []


CSS = """
#result .caption-label, #cmp .caption-label {font-size: 12px}
footer {display: none !important}
"""


def retry_reads(component, tries=40, wait=0.05):
    """Retry a Gradio image input while its uploaded file is still being written.

    Gradio names uploads by content hash. Searching again with the SAME drawing finds the file
    already there; on Windows os.rename cannot replace it, so Gradio copies over it in the
    background after answering the browser, and the search may read a half-written PNG
    (UnidentifiedImageError / "broken PNG file"). The file is complete a moment later.
    """
    read = component.preprocess

    def preprocess(payload):
        for i in range(tries):
            try:
                return read(payload)
            except (OSError, SyntaxError):  # UnidentifiedImageError is an OSError
                if i == tries - 1:
                    raise
                time.sleep(wait)

    component.preprocess = preprocess
    return component


def build_app():
    import gradio as gr

    models = available_models()
    choices = [LABELS[m] for m in models]
    default_model = LABELS["E4"] if "E4" in models else choices[-1]
    gal_labels = list(GALLERIES)
    full_ready = "E4" in models and features_path("E4", "sketchy_all").exists()
    default_gal = gal_labels[0] if full_ready else gal_labels[1]
    have_photos = bool(ARGS.sketchy_photo_root or ARGS.flickr_photo_root)

    with gr.Blocks(title="SBIR · Vẽ là tìm") as demo:
        gr.Markdown("# Vẽ là tìm\nTìm ảnh thật bằng hình vẽ tay · CS406 – Xử lý ảnh và Ứng dụng")
        if not have_photos:
            gr.Markdown("> Không tìm thấy thư mục ảnh: kết quả hiển thị dạng ô ghi tên lớp. "
                        "Thêm `--sketchy_photo_root` / `--flickr_photo_root` để xem ảnh thật.")
        tab = gr.State("draw")
        with gr.Row():
            with gr.Column(scale=2, min_width=340):
                with gr.Tabs():
                    with gr.Tab("Vẽ") as t_draw:
                        pad = gr.Sketchpad(type="pil", image_mode="RGBA", canvas_size=(512, 512),
                                           brush=gr.Brush(default_size=6, colors=["#000000"], color_mode="fixed"),
                                           label="Chọn bút (biểu tượng cọ bên trái) rồi vẽ một vật")
                    with gr.Tab("Tải ảnh") as t_up:
                        up = gr.Image(type="pil", label="Ảnh sketch (vẽ trên máy hoặc chụp từ giấy)",
                                      sources=["upload", "clipboard"], height=300)
                        paper = gr.Checkbox(label="Ảnh chụp từ giấy: làm sạch nền trước khi tìm", value=False)
                        if examples():
                            gr.Examples(examples(), inputs=[up], label="Sketch nhóm tự vẽ (E6)",
                                        examples_per_page=12)
                retry_reads(pad)
                retry_reads(up)
                t_draw.select(lambda: "draw", None, tab)
                t_up.select(lambda: "upload", None, tab)
                model = gr.Radio(choices, value=default_model, label="Phương pháp")
                gal = gr.Radio(gal_labels, value=default_gal, label="Kho ảnh")
                k = gr.Slider(5, 40, value=15, step=1, label="Số kết quả (top-K)")
                with gr.Row():
                    go = gr.Button("Tìm ảnh", variant="primary")
                    cmp = gr.Button(f"So sánh {' · '.join(models)}")
                seen = gr.Image(label="Ảnh mô hình nhận vào (sau tiền xử lý)", height=200, interactive=False)
            with gr.Column(scale=3):
                status = gr.Markdown("Vẽ một vật rồi bấm **Tìm ảnh**. Kho “21 lớp chưa học” dùng để kiểm tra "
                                     "khả năng nhận ra lớp mô hình chưa từng được huấn luyện.")
                result = gr.Gallery(label="Kết quả", columns=5, height=560, object_fit="cover",
                                    elem_id="result")
                with gr.Accordion("So sánh các phương pháp (top-5)", open=False, elem_id="cmp") as acc:
                    cmp_out = []
                    for mid in LABELS:
                        vis = mid in models
                        md = gr.Markdown(f"**{LABELS[mid]}**", visible=vis)
                        g = gr.Gallery(columns=5, rows=1, height=230, object_fit="cover",
                                       show_label=False, visible=vis)
                        cmp_out += [g, md]

        go.click(run_one, [tab, pad, up, paper, model, gal, k], [seen, result, status])
        cmp.click(lambda: gr.Accordion(open=True), None, acc).then(
            run_compare, [tab, pad, up, paper, gal], [seen] + cmp_out)
    return demo


def main():
    global ARGS
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sketchy_photo_root", default=os.environ.get("SKETCHY_PHOTO_ROOT", ""))
    ap.add_argument("--flickr_photo_root", default=os.environ.get("FLICKR_PHOTO_ROOT", ""))
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--share", action="store_true", help="public Gradio link (Kaggle / Colab)")
    ap.add_argument("--preload", action="store_true", help="load CLIP, E4 and the default collection first")
    ARGS = ap.parse_args()
    for name, ds in (("sketchy_photo_root", "sketchy"), ("flickr_photo_root", "flickr15k")):
        if not getattr(ARGS, name) and DEFAULT_ROOTS[ds].exists():
            setattr(ARGS, name, str(DEFAULT_ROOTS[ds]))
    print("models:", available_models(), "| photos:", ARGS.sketchy_photo_root or "-", ARGS.flickr_photo_root or "-")
    if ARGS.preload:
        clip_base()
        if "E4" in available_models():
            prompted("E4")
            for stem in ("sketchy_all", "sketchy_test"):
                gallery_index("E4", stem)
    roots = [r for r in (ARGS.sketchy_photo_root, ARGS.flickr_photo_root) if r]
    build_app().launch(server_port=ARGS.port, share=ARGS.share, allowed_paths=roots, css=CSS)


if __name__ == "__main__":
    main()
