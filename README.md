# Truy vấn ảnh bằng hình phác thảo (Sketch-Based Image Retrieval)

Đồ án môn **CS406 – Xử lý ảnh và Ứng dụng**.

- **Input:** một hình vẽ tay (vẽ trên máy hoặc chụp từ giấy).
- **Output:** top-K ảnh thật giống nhất trong kho ảnh, kèm điểm tương đồng.
- **Thiết lập:** zero-shot mức lớp. Mô hình được đánh giá trên **21 lớp chưa từng thấy khi huấn luyện** của Sketchy Extended, và trên Flickr15K.

| Thí nghiệm | Phương pháp |
|---|---|
| E1 | Canny + Dense HOG + Bag-of-Visual-Words (K = 1000) + spatial pyramid → vector 5000 chiều |
| E2 | CLIP ViT-B/32 giữ nguyên, không huấn luyện |
| E3 | CLIP + prompt học được + LayerNorm riêng mỗi nhánh, chỉ triplet loss |
| E4 | E3 + classification loss qua text encoder của CLIP (λ = 0.5, τ = 0.03 chọn trên tập val) |
| E5 | So sánh tổng hợp, chi phí, phân tích lỗi (`results/E5/E5_report.md`) |
| E6 | Kiểm thử trên 46 sketch nhóm tự vẽ (canvas và giấy chụp) |

Phương pháp E3/E4 được cài đặt lại theo Sain et al., *CLIP for All Things Zero-Shot Sketch-Based Image Retrieval, Fine-Grained or Not*, CVPR 2023 (arXiv 2303.13440).

## Kết quả chính (tập test)

| | Sketchy mAP@200 | Sketchy P@10 | Sketchy MRR | Flickr15K mAP@200 |
|---|---|---|---|---|
| E1 · Canny + HOG + BoVW | 0.054 | 0.236 | 0.414 | 0.101 |
| E2 · CLIP giữ nguyên | 0.172 | 0.273 | 0.400 | 0.218 |
| E3 · + prompt + LayerNorm | 0.639 | 0.764 | 0.829 | 0.475 |
| **E4 · + L_cls (τ = 0.03)** | **0.683** | **0.789** | **0.842** | **0.504** |

Theo cách tính `mAP@200_topk_hit` mà nhiều code ZS-SBIR dùng, E4 đạt **0.782** (bài báo: 0.723). Chi tiết, biểu đồ và phân tích lỗi: [`results/E5/E5_report.md`](results/E5/E5_report.md). Sketch tự vẽ: [`results/E6_tau003/`](results/E6_tau003).

---

## 1. Cấu trúc thư mục

```text
app/demo.py                    Demo Gradio: vẽ / tải sketch → top-K ảnh, so sánh E1–E4
sbir/
  evaluate.py                  P@K, AP, mAP, mAP@200 (2 cách chuẩn hoá)
  traditional/                 E1: tiền xử lý, Dense HOG, codebook BoVW + spatial pyramid
  deep/prompt_clip.py          E3/E4: CLIP + prompt + LayerNorm từng nhánh (+ sanity check)
  deep/train.py                Huấn luyện E3/E4, chọn epoch trên val, đánh giá test
  deep/losses.py               Triplet loss, classification loss qua text encoder
scripts/
  prepare_data.py              Thống kê dữ liệu + chia zero-shot (chia theo lớp, chống rò rỉ)
  verify_splits.py             Kiểm tra tự động: không lớp nào / cặp sketch–ảnh nào ở 2 tập
  cache_images.py              Cache ảnh thật cạnh ngắn 256 px (sketch luôn đọc bản gốc)
  run_e1_baseline.py           E1
  run_e2_frozen.py             E2
  run_e5_summary.py            E5: bảng, biểu đồ, MRR, chọn τ, phân tích lỗi, báo cáo
  run_e6_custom.py             E6: sketch tự vẽ;  collect_e6.py: công cụ thu sketch
  run_qualitative.py           t-SNE E2 so với E4
  build_handoff.py             Nghiệm thu output E1–E4 → results/handoff/manifest.json
  build_demo_gallery.py        Mã hoá toàn bộ 73,002 ảnh Sketchy cho demo
notebooks/                     Notebook Kaggle 00–08 (mỗi thí nghiệm một notebook)
configs/                       Siêu tham số E1 và E2–E4
data/splits/                   Split cố định (đã commit): 94 train / 10 val / 21 test lớp
results/<thí nghiệm>/          metrics.json, history.json, hình (đã commit)
checkpoints/<lượt>/prompts_best.pt   Prompt + LayerNorm học được (~370 KB, đã commit)
weights/E1/codebook_k1000.pkl  Codebook E1 (đã commit)
features/                      Vector gallery (~26–75 MB mỗi mô hình, KHÔNG commit, xem mục 3)
tests/                         30 test (pytest)
report/                        Báo cáo LaTeX (main.tex, references.bib)
docs/                          Slide trình bày, đề bài, đề xuất, kế hoạch, bài báo gốc; docs/old/: bản cũ
```

## 2. Cài đặt (Installation)

Python 3.10 trở lên.

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows;  Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
pytest                             # 30 test, khoảng 15 giây
```

Ghi chú:
- Cần `opencv-python` bản 4.x: bản 5.x không có `HOGDescriptor`, nên E1 không chạy được.
- Lần chạy đầu, open_clip tự tải trọng số CLIP ViT-B/32 (khoảng 600 MB) từ HuggingFace.
- Huấn luyện chạy trên GPU (Kaggle T4). Demo và E5 chạy được hoàn toàn trên CPU.
- Trên Windows, nếu chuyển hướng output ra file hoặc pipe mà gặp `UnicodeEncodeError` (log có tiếng Việt), đặt `set PYTHONUTF8=1` (PowerShell: `$env:PYTHONUTF8=1`) trước khi chạy.

## 3. Dữ liệu (Dataset)

| Bộ dữ liệu | Vai trò | Quy mô | Đặt ở |
|---|---|---|---|
| Sketchy Extended | Train / val / test | 125 lớp, 73,002 ảnh, 75,481 sketch | `<sketchy_root>/train`, `<sketchy_root>/val` |
| Flickr15K | Chỉ test | 33 lớp hình dạng, 14,660 ảnh (159 ảnh nhiễu), 330 sketch | `<flickr_root>/images`, `sketches`, `list_images.txt` |

Trên Kaggle, nhóm dùng các dataset `hongonthi/sketchyextended`, `hongonthi/flickr15k` và bản cache ảnh `hongonthi/sbir-cache-256-photos`.

**Chia zero-shot** (đã có sẵn trong `data/splits/`, không cần tạo lại): 21 lớp test theo split chuẩn của Yelamarthi et al. (không thuộc ImageNet-1k). 104 lớp còn lại chia thành 94 lớp train và 10 lớp val (seed 42). Chia theo **lớp**, trước mọi bước xử lý. Epoch và τ chỉ được chọn trên tập val. Lưu ý: hai giá trị τ thử đầu tiên (0.01, 0.07) từng được chấm trên test trước khi chuyển sang chọn theo val; τ = 0.03 được chọn theo val rồi mới chấm test (chi tiết trong báo cáo, mục chọn siêu tham số).

```bash
python scripts/prepare_data.py --sketchy_root <raw>/sketchy --flickr_root <raw>/Flickr15K \
    --out_dir data/prep --class_split_csv data/splits/sketchy_class_splits.csv   # tạo lại đúng split đã commit
python scripts/verify_splits.py --split_file data/splits/sketchy_zero_shot_splits.csv
python scripts/cache_images.py --help     # cache ảnh 256 px (tuỳ chọn, giúp đọc ảnh nhanh hơn)
```

**Vector gallery (`features/`)** quá lớn để commit. Có hai cách để có:
1. Tải output của các notebook Kaggle (các file `*_features.zip`) rồi giải nén vào `features/`. Đây là cách nhóm dùng.
2. Tự tạo lại bằng bước Testing ở mục 5 (cần GPU, hoặc CPU nếu chờ được lâu).

## 4. Huấn luyện (Training)

Mỗi thí nghiệm có notebook Kaggle tương ứng: `03` E2, `04` E1, `05` E3/E4, `06` chọn τ, `07` E6, `08` t-SNE. Lệnh tương đương:

```bash
# E1: codebook BoVW + mã hoá gallery (CPU)
python scripts/run_e1_baseline.py --sketchy_photo_root <cache>/sketchy --sketchy_sketch_root <raw>/sketchy \
    --flickr_photo_root <cache>/flickr15k --flickr_sketch_root <raw>/Flickr15K

# E2: CLIP giữ nguyên, không train
python scripts/run_e2_frozen.py --sketchy_csv data/splits/sketchy_zero_shot_splits.csv \
    --sketchy_root <raw>/sketchy --sketchy_photo_root <cache>/sketchy \
    --flickr_csv data/splits/flickr15k_splits.csv --flickr_root <raw>/Flickr15K --flickr_photo_root <cache>/flickr15k

# E3 (λ = 0) và E4 (λ = 0.5, τ = 0.03): 60 epoch, chọn epoch theo val mAP@200
COMMON="--sketchy_csv data/splits/sketchy_zero_shot_splits.csv --sketchy_root <raw>/sketchy \
  --sketchy_photo_root <cache>/sketchy --flickr_csv data/splits/flickr15k_splits.csv \
  --flickr_root <raw>/Flickr15K --flickr_photo_root <cache>/flickr15k"
python -m sbir.deep.train --exp E3        --lambda_cls 0            $COMMON --eval_test
python -m sbir.deep.train --exp E4_tau003 --lambda_cls 0.5 --tau 0.03 $COMMON --eval_test
# thêm --debug để thử nhanh khoảng 3 phút; --resume checkpoints/<exp>/prompts_last.pt khi bị ngắt
```

Cấu hình E3/E4: CLIP ViT-B/32 khoá, chỉ học prompt 3×768 mỗi nhánh và các LayerNorm (84,480 tham số). Adam lr 1e-5, batch 64, 60 epoch, lề triplet 0.3, AMP. τ được chọn trong {0.01, 0.03, 0.05, 0.07, 0.1, 0.2} **chỉ bằng tập val** (notebook 06).

## 5. Đánh giá (Testing)

```bash
# Đánh giá test cho một checkpoint có sẵn (không train)
python -m sbir.deep.train --exp E4_tau003 --lambda_cls 0.5 --tau 0.03 $COMMON \
    --eval_only checkpoints/E4_tau003/prompts_best.pt

# E5: bảng so sánh, MRR, chọn τ, chi phí, phân tích lỗi; tự tính lại số liệu từ features/ để đối chiếu
python scripts/run_e5_summary.py --sketchy_root <raw>/sketchy --sketchy_photo_root <raw>/sketchy

# E6: sketch tự vẽ
python scripts/run_e6_custom.py --sketchy_photo_root <cache>/sketchy

# Bản đồ attention của token CLS (E2 vs E4) trên một sketch và một ảnh, dùng cho slide attention (CPU)
python scripts/attention_maps.py --sketch data/e6/canvas/giraffe_01.png \
    --photo <raw>/sketchy/photo/giraffe/<ảnh>.jpg --out_dir results/attention

# Nghiệm thu output E1–E4 trước khi chạy demo
python scripts/build_handoff.py
```

## 6. Demo

```bash
python scripts/build_handoff.py                                  # tạo results/handoff/manifest.json
python scripts/build_demo_gallery.py --sketchy_root <raw>/sketchy  # tuỳ chọn: kho đủ 125 lớp (CPU, khoảng 1 giờ mỗi mô hình)
python app/demo.py --preload --sketchy_photo_root <raw>/sketchy --flickr_photo_root <raw>/Flickr15K
```

Mở http://localhost:7860. Nếu đặt dữ liệu ở `data/demogalary/sketchy/sketchy` và `data/demogalary/flicker/Flickr15K`, demo tự nhận thư mục ảnh, không cần truyền tham số.

- **Đầu vào:** vẽ trên canvas, hoặc tải ảnh lên (có tuỳ chọn làm sạch nền cho ảnh chụp từ giấy). Có sẵn sketch E6 làm ví dụ.
- **Phương pháp:** E1, E2, E3, E4 (mặc định E4). Nút **So sánh** hiện top-5 của cả bốn phương pháp cho cùng một hình vẽ.
- **Kho ảnh:** Sketchy toàn bộ 125 lớp (73,002 ảnh), Sketchy chỉ 21 lớp chưa học (thiết lập zero-shot), hoặc Flickr15K.
- **Kết quả:** top-K ảnh kèm tên lớp và điểm tương đồng; thời gian mã hoá sketch (khoảng 50–100 ms trên CPU) và thời gian tìm (khoảng 5 ms cho 73 nghìn ảnh).
- Thêm `--share` để có link công khai khi chạy trên Kaggle hoặc Colab.

## Tài liệu tham khảo chính

- A. Sain et al. *CLIP for All Things Zero-Shot Sketch-Based Image Retrieval, Fine-Grained or Not.* CVPR 2023.
- A. Radford et al. *Learning Transferable Visual Models From Natural Language Supervision* (CLIP). ICML 2021.
- M. Jia et al. *Visual Prompt Tuning.* ECCV 2022.
- P. Sangkloy et al. *The Sketchy Database.* SIGGRAPH 2016; S. K. Yelamarthi et al. *A Zero-Shot Framework for Sketch-Based Image Retrieval.* ECCV 2018.
- R. Hu, J. Collomosse. *A Performance Evaluation of Gradient Field HOG Descriptor for Sketch Based Image Retrieval* (Flickr15K). CVIU 2013.
