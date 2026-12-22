"""CLS attention maps of E2 (frozen CLIP) and E4 (CLIP + prompts) on one sketch and one photo.

For each image the script runs the same forward pass as PromptedCLIP.encode_image, but
records the attention of the CLS token in every Transformer layer (averaged over the 12
heads). It checks that the output vector equals encode_image, then saves:

  <out_dir>/in_{sketch,photo}.png              the 224x224 model input
  <out_dir>/ov_{E2,E4}_{sketch,photo}.png      last-layer CLS -> 49 patches, drawn on the input
  <out_dir>/{E2,E4}_{sketch,photo}_last.npy    the 7x7 maps
  <out_dir>/stats.json                         share of attention on stroke cells (sketch),
                                               CLS attention to the 3 prompts per layer (E4)

One example per image, not a test-set statistic. Used for the attention slide.

Usage (CPU is enough):
    python scripts/attention_maps.py \
        --sketch data/e6/canvas/giraffe_01.png \
        --photo  <sketchy>/val/photo/giraffe/ext_1.jpg \
        --e4_ckpt checkpoints/E4_tau003/prompts_best.pt \
        --out_dir results/attention
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.cm as cm
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sbir.deep.prompt_clip import build_prompted_clip  # noqa: E402

CLIP_MEAN = np.array([0.48145466, 0.4578275, 0.40821073])
CLIP_STD = np.array([0.26862954, 0.26130258, 0.27577711])


def crop_to_strokes(img: Image.Image, size: int = 512, pad: float = 0.10) -> Image.Image:
    """Tight square crop around the strokes, as the demo does before searching (app/demo.py)."""
    g = np.array(img.convert("L"))
    ys, xs = np.where(g < 200)
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    side = int(max(x1 - x0, y1 - y0) * (1 + 2 * pad)) + 1
    cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
    canvas = Image.new("RGB", (side, side), "white")
    canvas.paste(img.convert("RGB"), (side // 2 - cx, side // 2 - cy))
    return canvas.resize((size, size), Image.LANCZOS)


@torch.no_grad()
def forward_with_attention(model, x, visual, prompts, num_prompts):
    """PromptedCLIP.encode_image (shallow prompts), also returning head-averaged attention per layer."""
    v = visual
    x = v.conv1(x)
    B, D = x.shape[:2]
    x = x.reshape(B, D, -1).permute(0, 2, 1)
    x = torch.cat([v.class_embedding.to(x.dtype).expand(B, 1, D), x], 1) + v.positional_embedding.to(x.dtype)
    x = v.ln_pre(x)
    if num_prompts:
        x = torch.cat([x[:, :1], prompts[0].to(x.dtype).expand(B, num_prompts, D), x[:, 1:]], 1)
    maps = []
    for blk in v.transformer.resblocks:
        y = blk.ln_1(x)
        a = blk.attn
        q, k, _ = F.linear(y, a.in_proj_weight, a.in_proj_bias).chunk(3, -1)
        H = a.num_heads
        q = q.reshape(B, -1, H, D // H).transpose(1, 2)
        k = k.reshape(B, -1, H, D // H).transpose(1, 2)
        att = (q @ k.transpose(-1, -2) / (D // H) ** 0.5).softmax(-1)
        maps.append(att.mean(1)[0])
        x = model._run_block(blk, x)
    feat = F.normalize(v.ln_post(x[:, 0]) @ v.proj, dim=-1)
    return feat, maps


def overlay(img: Image.Image, m: np.ndarray, alpha: float = 0.55) -> Image.Image:
    m = (m - m.min()) / (m.max() - m.min() + 1e-9)
    heat = Image.fromarray((cm.inferno(m)[..., :3] * 255).astype(np.uint8)).resize(img.size, Image.NEAREST)
    return Image.blend(img.convert("RGB"), heat, alpha)


def stroke_cells(x_img: np.ndarray, min_pixels: int = 10) -> np.ndarray:
    """7x7 mask of the 32x32 patches that contain strokes (dark pixels) in the 224x224 input."""
    g = x_img.mean(-1)
    return np.array([[(g[r * 32:(r + 1) * 32, c * 32:(c + 1) * 32] < 150).sum() >= min_pixels
                      for c in range(7)] for r in range(7)])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sketch", required=True)
    ap.add_argument("--photo", required=True)
    ap.add_argument("--e4_ckpt", default="checkpoints/E4_tau003/prompts_best.pt")
    ap.add_argument("--out_dir", default="results/attention")
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    model, _, pre = build_prompted_clip("ViT-B-32", "openai")
    state = torch.load(args.e4_ckpt, map_location="cpu", weights_only=False)["prompts"]
    model.load_prompt_state_dict(state)
    model.eval()

    images = {"sketch": crop_to_strokes(Image.open(args.sketch)), "photo": Image.open(args.photo).convert("RGB")}
    stats = {"e4_ckpt": args.e4_ckpt, "sketch": args.sketch, "photo": args.photo,
             "note": "last-layer CLS attention, mean over 12 heads; one example, not a test-set statistic"}
    for name, img in images.items():
        x = pre(img).unsqueeze(0)
        x_img = ((x[0].permute(1, 2, 0).numpy() * CLIP_STD + CLIP_MEAN).clip(0, 1) * 255).astype(np.uint8)
        Image.fromarray(x_img).save(out / f"in_{name}.png")
        shown = Image.fromarray(x_img).resize((448, 448), Image.BICUBIC)
        mask = stroke_cells(x_img) if name == "sketch" else None
        for tag, visual, prompts, M in (("E2", model.clip_model.visual, None, 0),
                                        ("E4", model._visual(name), model._prompts(name), model.num_prompts)):
            feat, maps = forward_with_attention(model, x, visual, prompts, M)
            ref = model.clip_model.encode_image(x) if tag == "E2" else model.encode_image(x, name)
            diff = float((feat - F.normalize(ref.float(), dim=-1)).abs().max())
            assert diff < 1e-4, f"{tag} {name}: forward differs from encode_image ({diff})"
            last = maps[-1][0, 1 + M:].reshape(7, 7).numpy()
            np.save(out / f"{tag}_{name}_last.npy", last)
            overlay(shown, last).save(out / f"ov_{tag}_{name}.png")
            rec = {"max_abs_diff_vs_encode_image": diff,
                   "top_cell_row_col": [int(i) for i in np.unravel_index(last.argmax(), last.shape)]}
            if mask is not None:
                rec["share_on_stroke_cells"] = round(float(last[mask].sum() / last.sum()), 4)
                rec["top_cell_has_strokes"] = bool(mask[tuple(rec["top_cell_row_col"])])
            if M:
                rec["cls_to_prompts_per_layer"] = [round(float(m[0, 1:1 + M].sum()), 4) for m in maps]
            stats[f"{tag}_{name}"] = rec
            print(tag, name, {k: v for k, v in rec.items() if k != "cls_to_prompts_per_layer"})
    if mask is not None:
        stats["stroke_cells"] = int(mask.sum())
    json.dump(stats, open(out / "stats.json", "w"), indent=1)
    print("->", out)


if __name__ == "__main__":
    main()
