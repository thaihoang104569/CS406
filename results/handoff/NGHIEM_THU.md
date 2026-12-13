# Nghiệm thu output E1–E4 (input cho demo / E6)

> Sinh tự động bởi `scripts/build_handoff.py` lúc 2026-12-13 17:18 (commit `cc9d65a`). Bản máy đọc: `results/handoff/manifest.json`.

## 1. Tổng quan

| Mô hình | Trạng thái | Sketchy mAP@200 | Sketchy P@10 | Flickr15K mAP@200 | Bộ mã hoá truy vấn | Features gallery trên máy |
|---|---|---|---|---|---|---|
| **E1** Canny + HOG + BoVW (K=1000, SPM 5000-D) | ⚠️ WARN | 0.0542 | 0.2363 | 0.1012 | `weights/E1/codebook_k1000.pkl` | sketchy, flickr15k |
| **E2** CLIP ViT-B/32 đóng băng | ✅ OK | 0.1725 | 0.2725 | 0.2178 | open_clip ViT-B-32/openai | sketchy, flickr15k |
| **E3** CLIP + prompt + LayerNorm, chỉ L_tri | ✅ OK | 0.6391 | 0.7636 | 0.4754 | open_clip ViT-B-32/openai + `checkpoints/E3/prompts_best.pt` | sketchy, flickr15k |
| **E4** CLIP + prompt + LayerNorm + L_cls (τ chọn theo val) | ✅ OK | 0.6831 | 0.7893 | 0.5037 | open_clip ViT-B-32/openai + `checkpoints/E4_tau003/prompts_best.pt` | sketchy, flickr15k |

**Mô hình mặc định cho demo: E4** — val mAP@200 cao nhất (0.789), đúng quy tắc chọn mô hình theo val.

## 2. Chi tiết từng file

| Mô hình | File | Loại | Kích thước | Git | Kiểm tra |
|---|---|---|---|---|---|
| E1 | `results/E1/metrics.json` | metrics | 10 KB | ✓ | có |
| E1 | `weights/E1/codebook_k1000.pkl` | weights | 2.5 MB | ✓ | có |
| E1 | `features/E1/sketchy_test_photo.npy` (+ .csv) | features | 104.5 MB | chỉ trên máy | 10,453 × 5000 float16, norm [0.0, 1.0], cùng thứ tự ảnh |
| E1 | `features/E1/flickr15k_test_photo.npy` (+ .csv) | features | 146.6 MB | chỉ trên máy | 14,660 × 5000 float16, norm [1.0, 1.0], cùng thứ tự ảnh |
| E2 | `results/E2/metrics.json` | metrics | 12 KB | ✓ | có |
| E2 | `features/E2/sketchy_test_photo.npy` (+ .csv) | features | 10.7 MB | chỉ trên máy | 10,453 × 512 float16, norm [1.0, 1.0], cùng thứ tự ảnh |
| E2 | `features/E2/flickr15k_test_photo.npy` (+ .csv) | features | 15.0 MB | chỉ trên máy | 14,660 × 512 float16, norm [1.0, 1.0], cùng thứ tự ảnh |
| E3 | `results/E3/metrics.json` | metrics | 31 KB | ✓ | có |
| E3 | `checkpoints/E3/prompts_best.pt` | checkpoint | 0.4 MB | ✓ | có, checkpoint hợp lệ |
| E3 | `features/E3/sketchy_test_photo.npy` (+ .csv) | features | 10.7 MB | chỉ trên máy | 10,453 × 512 float16, norm [1.0, 1.0], cùng thứ tự ảnh |
| E3 | `features/E3/flickr15k_test_photo.npy` (+ .csv) | features | 15.0 MB | chỉ trên máy | 14,660 × 512 float16, norm [1.0, 1.0], cùng thứ tự ảnh |
| E4 | `results/E4_tau003/metrics.json` | metrics | 10 KB | chỉ trên máy | có |
| E4 | `checkpoints/E4_tau003/prompts_best.pt` | checkpoint | 0.4 MB | ✓ | có, checkpoint hợp lệ |
| E4 | `features/E4_tau003/sketchy_test_photo.npy` (+ .csv) | features | 10.7 MB | chỉ trên máy | 10,453 × 512 float16, norm [1.0, 1.0], cùng thứ tự ảnh |
| E4 | `features/E4_tau003/flickr15k_test_photo.npy` (+ .csv) | features | 15.0 MB | chỉ trên máy | 14,660 × 512 float16, norm [1.0, 1.0], cùng thứ tự ảnh |

## 3. Cấu hình của lượt chạy

| Mô hình | Commit lượt chạy | Cấu hình |
|---|---|---|
| E1 | `unknown` | k_words=1000 |
| E2 | `3bb90ba` | model=ViT-B-32, pretrained=openai, batch_size=256 |
| E3 | `512916b` | model=ViT-B-32, pretrained=openai, lambda_cls=0.0, epochs=60, lr=1e-05, batch_size=64, best_epoch=16, best_val_mAP@200=0.7749 |
| E4 | `cc9d65a` | model=ViT-B-32, pretrained=openai, lambda_cls=0.5, tau=0.03, epochs=60, lr=1e-05, batch_size=64, best_epoch=53, best_val_mAP@200=0.7888 |

## 4. Gallery dùng chung

| Gallery | Split CSV | Số ảnh | Số lớp | Ảnh nhiễu | Ảnh gốc (Kaggle) |
|---|---|---|---|---|---|
| sketchy_test | `data/splits/sketchy_zero_shot_splits.csv` | 10,453 | 21 | 0 | `/kaggle/input/datasets/hongonthi/sbir-cache-256-photos/sketchy` |
| flickr15k_test | `data/splits/flickr15k_splits.csv` | 14,660 | 33 | 159 | `/kaggle/input/datasets/hongonthi/sbir-cache-256-photos/flickr15k` |

Đường dẫn ảnh = `photo_root` + cột `filepath` của split CSV (lọc `split == test`, `item_type == photo`). Thứ tự dòng trong `features/<model>/<gallery>_photo.csv` khớp `item_id` của split CSV.

## 5. Vấn đề cần xử lý trước khi làm demo

- ⚠️ **E1**: metrics.json không ghi git commit
- ⚠️ **Features không nằm trong git** (`features/` bị `.gitignore`, ~26 MB mỗi mô hình): máy chạy demo cần nhận thư mục `features/` qua Kaggle dataset / Drive, hoặc mã hoá lại gallery.
- ⚠️ **Ảnh gallery** không có trên máy (chỉ có trên Kaggle): demo chạy local cần tải cache 256 px của gallery test (Sketchy test ~10k ảnh, Flickr15K ~15k ảnh) hoặc chạy demo trên Kaggle.

## 6. Cách demo nạp một mô hình

```python
import json, numpy as np, pandas as pd
man = json.load(open('results/handoff/manifest.json', encoding='utf-8'))
m = next(x for x in man['models'] if x['id'] == man['recommended_default'])
g = m['gallery_features']['sketchy_test']
gallery = np.load(g['npy']['path']).astype('float32')    # (N, 512), đã chuẩn hoá L2
items = pd.read_csv(g['csv']['path'])                    # item_id, category (cùng thứ tự)
# encoder: build_prompted_clip('ViT-B-32', 'openai'); model.load_prompt_state_dict(
#          torch.load(m['encoder']['weights'][0], weights_only=False)['prompts'])
# truy vấn: f = model.encode_sketch(x); top-k = argsort(-(gallery @ f))
```
