# E5 · So sánh tổng hợp và chi phí

Sinh tự động bởi `scripts/run_e5_summary.py` từ `results/*/metrics.json`, `history.json` và `features/`. Mọi số trên tập test; epoch chọn theo tập val 10 lớp.

## 1. Độ chính xác

### Sketchy (21 lớp unseen)

| exp | method | mAP | mAP@200 | mAP@200_topk_hit | P@10 | P@100 | P@200 |
|---|---|---|---|---|---|---|---|
| E1 | E1 Canny+HOG+BoVW | 0.106 | 0.054 | 0.213 | 0.236 | 0.166 | 0.146 |
| E2 | E2 CLIP đóng băng | 0.247 | 0.172 | 0.300 | 0.273 | 0.272 | 0.291 |
| E2-text | E2 biến thể văn bản | 0.689 | 0.679 | 0.714 | 0.718 | 0.708 | 0.690 |
| E3 | E3 +prompt+LN, L_tri | 0.674 | 0.639 | 0.749 | 0.764 | 0.738 | 0.711 |
| E4 | E4 +L_cls τ=0.01 | 0.644 | 0.603 | 0.723 | 0.730 | 0.712 | 0.687 |
| E4_tau007 | E4 +L_cls τ=0.07 | 0.671 | 0.636 | 0.750 | 0.767 | 0.737 | 0.709 |

### Flickr15K (33 lớp)

| exp | method | mAP | mAP@200 | mAP@200_topk_hit | P@10 | P@100 | P@200 |
|---|---|---|---|---|---|---|---|
| E1 | E1 Canny+HOG+BoVW | 0.117 | 0.101 | 0.271 | 0.298 | 0.207 | 0.172 |
| E2 | E2 CLIP đóng băng | 0.238 | 0.218 | 0.308 | 0.323 | 0.241 | 0.202 |
| E2-text | E2 biến thể văn bản | 0.414 | 0.388 | 0.413 | 0.409 | 0.350 | 0.298 |
| E3 | E3 +prompt+LN, L_tri | 0.523 | 0.475 | 0.554 | 0.547 | 0.479 | 0.417 |
| E4 | E4 +L_cls τ=0.01 | 0.463 | 0.421 | 0.505 | 0.497 | 0.434 | 0.375 |
| E4_tau007 | E4 +L_cls τ=0.07 | 0.500 | 0.460 | 0.539 | 0.539 | 0.458 | 0.399 |

mAP@200 = chuẩn hoá theo min(R, 200); `mAP@200_topk_hit` = chuẩn hoá theo số ảnh đúng trong top-200 (cách nhiều code ZS-SBIR, có thể là cách bài báo dùng).

## 2. Ablation (mAP@200)

| bước | thay đổi | dataset | trước | sau | Δ | × |
|---|---|---|---|---|---|---|
| E1 → E2 | Học sâu thay đặc trưng thủ công | sketchy_test | 0.054 | 0.172 | 0.118 | 3.182 |
| E1 → E2 | Học sâu thay đặc trưng thủ công | flickr15k_test | 0.101 | 0.218 | 0.117 | 2.153 |
| E2 → E3 | + prompt, LayerNorm, triplet | sketchy_test | 0.172 | 0.639 | 0.467 | 3.705 |
| E2 → E3 | + prompt, LayerNorm, triplet | flickr15k_test | 0.218 | 0.475 | 0.258 | 2.183 |
| E3 → E4 | + L_cls (τ=0.01, cấu hình bài báo) | sketchy_test | 0.639 | 0.603 | -0.036 | 0.944 |
| E3 → E4 | + L_cls (τ=0.01, cấu hình bài báo) | flickr15k_test | 0.475 | 0.421 | -0.054 | 0.886 |
| E3 → E4_tau007 | + L_cls (τ=0.07) | sketchy_test | 0.639 | 0.636 | -0.003 | 0.995 |
| E3 → E4_tau007 | + L_cls (τ=0.07) | flickr15k_test | 0.475 | 0.460 | -0.016 | 0.967 |

## 3. Huấn luyện

| exp | epoch tốt nhất | val mAP@200 tốt nhất | val mAP@200 epoch 60 | giảm sau đỉnh | L_tri epoch 60 | L_cls epoch 60 |
|---|---|---|---|---|---|---|
| E3 | 16 | 0.775 | 0.764 | 0.011 | 0.029 | 0.000 |
| E4 | 52 | 0.756 | 0.756 | 0.000 | 0.068 | 0.961 |
| E4_tau007 | 10 | 0.781 | 0.760 | 0.020 | 0.024 | 3.307 |

## 4. Chi phí

| exp | method | dim | tham số học | train | GPU giờ | epoch chọn | encode ms/ảnh | index MB | query ms (Kaggle) | query ms (CPU, numpy) |
|---|---|---|---|---|---|---|---|---|---|---|
| E1 | E1 Canny+HOG+BoVW | 5000 | codebook K=1000 (k-means) | k-means, CPU | 0.00 |  |  | 209.06 | 1.82 |  |
| E2 | E2 CLIP đóng băng | 512 | 0 | không | 0.00 |  | 13.19 | 10.70 | 0.01 | 0.08 |
| E3 | E3 +prompt+LN, L_tri | 512 | 84,480 | 60 epoch, T4 | 7.30 | 16 | 19.34 | 10.70 |  | 0.08 |
| E4 | E4 +L_cls τ=0.01 | 512 | 84,480 | 60 epoch, T4 | 6.98 | 52 | 19.41 | 10.70 |  | 0.07 |
| E4_tau007 | E4 +L_cls τ=0.07 | 512 | 84,480 | 60 epoch, T4 | 7.56 | 10 | 20.11 | 10.70 |  | 0.07 |

Index = gallery Sketchy test (10.453 ảnh), float16 cho CLIP, float32 cho BoVW. `query ms (CPU, numpy)` đo trên cùng một máy cho mọi phương pháp có features.

## 5. Khoảng cách miền (Sketchy test)

| exp | cos sketch-photo cùng lớp | cos sketch-photo khác lớp | khoảng cách (cùng - khác) | cos sketch-sketch khác lớp |
|---|---|---|---|---|
| E2 | 0.658 | 0.584 | 0.074 | 0.808 |
| E3 | 0.468 | 0.139 | 0.329 | 0.245 |
| E4 | 0.460 | 0.208 | 0.252 | 0.453 |
| E4_tau007 | 0.473 | 0.170 | 0.303 | 0.274 |

## 6. Phân tích lỗi · E4_tau007 (chọn theo val mAP@200)

- 127 / 12694 truy vấn có AP@200 = 0; 5200 truy vấn có AP@200 ≥ 0,9.

Các cặp nhầm nhiều nhất (tỉ lệ ảnh trong top-10):

| sketch lớp | nhầm sang | tỉ lệ trong top-10 |
|---|---|---|
| door | window | 0.418 |
| saw | sword | 0.343 |
| songbird | seagull | 0.235 |
| rhinoceros | cow | 0.186 |
| saw | scissors | 0.176 |
| window | door | 0.144 |
| raccoon | rhinoceros | 0.120 |
| raccoon | cow | 0.095 |
| dolphin | seagull | 0.093 |
| cow | rhinoceros | 0.090 |
| raccoon | mouse | 0.088 |
| cabin | door | 0.084 |

## 7. Kiểm tra lại số liệu từ features

| exp | dataset | mAP@200 (json) | mAP@200 (tính lại) | sai khác lớn nhất | khớp |
|---|---|---|---|---|---|
| E2 | sketchy_test | 0.1725 | 0.1725 | 0.0001 | có |
| E2 | flickr15k_test | 0.2178 | 0.2178 | 0.0003 | có |
| E3 | sketchy_test | 0.6391 | 0.6391 | 0.0000 | có |
| E3 | flickr15k_test | 0.4754 | 0.4754 | 0.0001 | có |
| E4 | sketchy_test | 0.6030 | 0.6030 | 0.0000 | có |
| E4 | flickr15k_test | 0.4211 | 0.4212 | 0.0001 | có |
| E4_tau007 | sketchy_test | 0.6356 | 0.6356 | 0.0000 | có |
| E4_tau007 | flickr15k_test | 0.4598 | 0.4598 | 0.0000 | có |

## Hình

- `figures/fig1_main_map200.png`
- `figures/fig2_val_curves.png`
- `figures/fig3_per_class_sketchy.png`
- `figures/fig3b_per_class_flickr.png`
- `figures/fig4_confusion_top10.png`
- `figures/fig5_modality_gap.png`