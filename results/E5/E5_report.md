# E5 · So sánh tổng hợp và chi phí

> Sinh tự động bởi `scripts/run_e5_summary.py` từ `results/*/metrics.json`, `history.json` và `features/`. Chạy lại script để cập nhật; không sửa tay file này.

**Thiết lập chung.** Zero-shot SBIR mức lớp. Sketchy: train 94 lớp, val 10 lớp (chọn epoch), test 21 lớp unseen (12,694 sketch / 10,453 ảnh). Flickr15K chỉ dùng để test (330 sketch, 33 lớp, gallery 14,660 ảnh gồm cả ảnh nhiễu). Mọi mô hình học sâu dùng CLIP ViT-B/32; mỗi mô hình train được đánh giá bằng checkpoint có mAP@200 trên val cao nhất, tập test chỉ dùng một lần.

## Kết luận chính

1. **Học prompt + LayerNorm là bước quyết định.** E2 → E3 tăng mAP@200 Sketchy từ 0.172 lên 0.639 (×3.7), Flickr15K từ 0.218 lên 0.475 (×2.2), chỉ với 84,480 tham số học được.
2. **L_cls không cải thiện trong thiết lập của nhóm.** Với τ=0.07 (chọn theo val trong 2 giá trị), E4 − E3 = -0.003 trên Sketchy và -0.016 trên Flickr15K. Bài báo không công bố τ, và val thay đổi rõ theo τ (xem mục chọn τ).
3. **Mô hình chọn theo val: E4** (val mAP@200 0.781, epoch 10). Trên test: mAP@200 0.636, P@10 0.767; trên test, E3 cao hơn 0.003 (0.639), nằm trong mức dao động.
4. **So với bài báo (0.723).** Theo cách tính `topk_hit`, E3 / E4 đạt 0.749 / 0.750, dù nhóm train ít hơn 10 lớp và chọn epoch, τ trên tập val riêng.

## 1. Độ chính xác trên tập test

![mAP@200](figures/fig1_main_map200.png)

### Sketchy (21 lớp unseen)

| Thí nghiệm | Phương pháp | mAP | mAP@200 | mAP@200_topk_hit | P@10 | P@100 | P@200 |
|---|---|---|---|---|---|---|---|
| E1 | Canny + HOG + BoVW | 0.106 | 0.054 | 0.213 | 0.236 | 0.166 | 0.146 |
| E2 | CLIP đóng băng | 0.247 | 0.172 | 0.300 | 0.273 | 0.272 | 0.291 |
| E3 | + prompt + LayerNorm, L_tri (λ=0) | 0.674 | 0.639 | 0.749 | 0.764 | 0.738 | 0.711 |
| E4 | + L_cls, λ=0.5, τ chọn theo val | 0.671 | 0.636 | 0.750 | 0.767 | 0.737 | 0.709 |

### Flickr15K (33 lớp)

| Thí nghiệm | Phương pháp | mAP | mAP@200 | mAP@200_topk_hit | P@10 | P@100 | P@200 |
|---|---|---|---|---|---|---|---|
| E1 | Canny + HOG + BoVW | 0.117 | 0.101 | 0.271 | 0.298 | 0.207 | 0.172 |
| E2 | CLIP đóng băng | 0.238 | 0.218 | 0.308 | 0.323 | 0.241 | 0.202 |
| E3 | + prompt + LayerNorm, L_tri (λ=0) | 0.523 | 0.475 | 0.554 | 0.547 | 0.479 | 0.417 |
| E4 | + L_cls, λ=0.5, τ chọn theo val | 0.500 | 0.460 | 0.539 | 0.539 | 0.458 | 0.399 |

- **mAP@200**: AP trên top-200, chia cho min(số ảnh đúng trong gallery, 200). Đây là số chính của nhóm.
- **mAP@200_topk_hit**: AP trên top-200, chia cho số ảnh đúng *tìm được* trong top-200 (cách nhiều code ZS-SBIR dùng); luôn ≥ mAP@200. Dùng cột này khi so với bài báo.
- **mAP**: trên toàn gallery. **P@K**: tỉ lệ ảnh đúng trong K kết quả đầu.

## 2. Ablation (mAP@200)

| bước | thay đổi | dataset | trước | sau | Δ | tỉ lệ |
|---|---|---|---|---|---|---|
| E1 → E2 | Học sâu thay đặc trưng thủ công | Sketchy | 0.054 | 0.172 | 0.118 | 3.182 |
| E1 → E2 | Học sâu thay đặc trưng thủ công | Flickr15K | 0.101 | 0.218 | 0.117 | 2.153 |
| E2 → E3 | + prompt, LayerNorm, triplet | Sketchy | 0.172 | 0.639 | 0.467 | 3.705 |
| E2 → E3 | + prompt, LayerNorm, triplet | Flickr15K | 0.218 | 0.475 | 0.258 | 2.183 |
| E3 → E4 | + L_cls (λ=0.5, τ chọn theo val) | Sketchy | 0.639 | 0.636 | -0.003 | 0.995 |
| E3 → E4 | + L_cls (λ=0.5, τ chọn theo val) | Flickr15K | 0.475 | 0.460 | -0.016 | 0.967 |

Mỗi dòng thêm đúng một thành phần so với dòng trước; Δ âm nghĩa là thành phần đó làm giảm kết quả.

## 3. Quá trình huấn luyện

![val curves](figures/fig2_val_curves.png)

| Thí nghiệm | epoch tốt nhất | val mAP@200 tốt nhất | val mAP@200 epoch cuối | giảm sau đỉnh | L_tri epoch cuối | L_cls epoch cuối | số epoch |
|---|---|---|---|---|---|---|---|
| E3 | 16 | 0.775 | 0.764 | 0.011 | 0.029 | 0.000 | 60 |
| E4 | 10 | 0.781 | 0.760 | 0.020 | 0.024 | 3.307 | 60 |

- E3, E4 đạt đỉnh trên val sớm rồi giảm dần: train tiếp làm khớp quá mức vào 94 lớp train. Chọn epoch theo val giữ đúng checkpoint tốt; lấy epoch cuối sẽ mất đúng cột "giảm sau đỉnh".
- `L_cls` là tổng hai nhánh (sketch + photo) và phụ thuộc τ, không so sánh được giữa các τ khác nhau.

### Chọn nhiệt độ τ của L_cls (chỉ dùng tập val)

![tau](figures/fig2b_tau_selection.png)

| tau | val mAP@200 (≤20 epoch) | epoch | số epoch đã train | chọn |
|---|---|---|---|---|
| 0.01 | 0.740 | 20 | 60 |  |
| 0.07 | 0.781 | 10 | 60 | ✓ |

- Bài báo không công bố τ và code công khai không có L_cls, nên τ là siêu tham số nhóm phải chọn. Mỗi τ được so bằng mAP@200 tốt nhất trên val trong 20 epoch đầu; tập test không được dùng.
- Chọn **τ=0.07**; chỉ τ này được đánh giá trên test và báo cáo là E4.

## 4. Theo từng lớp (Sketchy test, E4)

![per class](figures/fig3_per_class_sketchy.png)

- Khó nhất: saw (0.10), door (0.23), bat (0.41), raccoon (0.43).
- Dễ nhất: pear (0.89), tree (0.87), scissors (0.81), wheelchair (0.79).
- Tăng nhiều nhất so với E2: pear (+0.72), cabin (+0.68), windmill (+0.67), helicopter (+0.66).
- E1 (đặc trưng thủ công) vượt CLIP đóng băng E2 ở: door, pear, saw, window.

Biểu đồ Flickr15K theo lớp: `figures/fig3b_per_class_flickr.png`.

## 5. Khoảng cách miền sketch–ảnh (Sketchy test)

![gap](figures/fig5_modality_gap.png)

| Thí nghiệm | cos sketch-photo cùng lớp | cos sketch-photo khác lớp | khoảng cách (cùng - khác) | cos sketch-sketch khác lớp |
|---|---|---|---|---|
| E2 | 0.658 | 0.584 | 0.074 | 0.808 |
| E3 | 0.468 | 0.139 | 0.329 | 0.245 |
| E4 | 0.473 | 0.170 | 0.303 | 0.274 |

- Với CLIP đóng băng (E2), hai sketch **khác lớp** giống nhau hơn (cos 0.81) so với sketch và ảnh **cùng lớp** (0.66): embedding gom theo *kiểu ảnh* (nét vẽ hay ảnh chụp) chứ không theo lớp. Đó là lý do E2 thấp.
- Sau khi học prompt (E3), khoảng cách cùng lớp − khác lớp tăng từ 0.07 lên 0.33, còn sketch khác lớp tách xa nhau (cos 0.25).

## 6. Phân tích lỗi (E4)

![confusion](figures/fig4_confusion_top10.png)

- 127 / 12,694 truy vấn (1.0%) không có ảnh đúng nào trong top-200 (AP@200 = 0); 5,200 truy vấn (41%) đạt AP@200 ≥ 0.9.
- Nhầm lẫn tập trung ở các cặp **hình dáng gần nhau**, không phải lỗi ngẫu nhiên:

| sketch lớp | nhầm sang | tỉ lệ ảnh trong top-10 |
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

30 truy vấn tệ nhất kèm top-10: `worst_queries.csv`. Hình ví dụ (`fig6_examples.png`) cần chạy script với `--sketchy_root` và `--sketchy_photo_root` ở nơi có ảnh (Kaggle).

## 7. Chi phí

| Thí nghiệm | Phương pháp | dim | tham số học | train | GPU giờ | epoch chọn | encode ms/ảnh | index MB | query ms (Kaggle) | query ms (CPU, numpy) |
|---|---|---|---|---|---|---|---|---|---|---|
| E1 | Canny + HOG + BoVW | 5000 | codebook K=1000 (k-means) | k-means, CPU | 0.00 |  |  | 209.06 | 1.82 |  |
| E2 | CLIP đóng băng | 512 | 0 | không | 0.00 |  | 13.19 | 10.70 | 0.01 | 0.12 |
| E3 | + prompt + LayerNorm, L_tri (λ=0) | 512 | 84,480 | 60 epoch, T4 | 7.30 | 16 | 19.34 | 10.70 |  | 0.11 |
| E4 | + L_cls, λ=0.5, τ chọn theo val | 512 | 84,480 | 60 epoch, T4 | 7.56 | 10 | 20.11 | 10.70 |  | 0.08 |

- Index = gallery Sketchy test (10,453 ảnh): float16 cho CLIP (512 chiều), float32 cho BoVW (5000 chiều).
- `query ms (Kaggle)`: E2 đo bằng FAISS trên GPU, E1 là thời gian tính ma trận tương đồng chia cho số truy vấn; không so trực tiếp được với nhau.
- `query ms (CPU, numpy)`: đo lại trên cùng một máy (1,000 truy vấn, tích vô hướng + top-200), dao động vài chục phần trăm giữa các lần chạy.
- `GPU giờ`: chỉ tính thời gian train trên T4, chưa gồm đánh giá val mỗi epoch.
- E3/E4 mã hoá chậm hơn E2 khoảng 7 ms/ảnh (đo trên Kaggle ở các lượt chạy khác nhau, chỉ mang tính tham khảo); kích thước index và tốc độ truy vấn giữ nguyên vì embedding vẫn 512 chiều.

## 8. Kiểm tra lại số liệu

Tính lại mọi chỉ số từ `features/*.npy` bằng `sbir/evaluate.py` và so với `metrics.json` của Kaggle (sai khác lớn nhất 0.0003, do lưu embedding ở float16):

| exp | dataset | mAP@200 (json) | mAP@200 (tính lại) | sai khác lớn nhất | khớp |
|---|---|---|---|---|---|
| E2 | Sketchy | 0.1725 | 0.1725 | 0.0001 | có |
| E2 | Flickr15K | 0.2178 | 0.2178 | 0.0003 | có |
| E3 | Sketchy | 0.6391 | 0.6391 | 0.0000 | có |
| E3 | Flickr15K | 0.4754 | 0.4754 | 0.0001 | có |
| E4 | Sketchy | 0.6356 | 0.6356 | 0.0000 | có |
| E4 | Flickr15K | 0.4598 | 0.4598 | 0.0000 | có |

## Lưu ý khi trích dẫn

- open_clip `ViT-B-32` dùng GELU, trong khi trọng số OpenAI được train với QuickGELU; áp dụng giống nhau cho E2–E4 nên so sánh vẫn công bằng, nhưng số tuyệt đối có thể thấp hơn nhẹ.
- Nhóm train trên 94 lớp (bài báo 104) vì tách 10 lớp làm val.
- τ (nhiệt độ của L_cls) và augmentation là lựa chọn của nhóm, bài báo không nêu. τ=0.01 (giá trị thử đầu tiên) từng được đánh giá trên test trước khi có quy trình chọn τ theo val; kết quả đó không dùng để chọn τ và không báo cáo ở đây.
