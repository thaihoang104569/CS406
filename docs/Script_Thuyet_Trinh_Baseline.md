# Script Thuyết Trình Đề Xuất Đồ Án CS406 (Phần 1 → Hết Baseline)

**Phạm vi:** Slide 1 → Slide 9 trong [SBIR Proposal – CS406.pptx](file:///home/hoang/Downloads/download/CS406/DoAn/docs/SBIR%20Proposal%20%E2%80%93%20CS406.pptx)  
**Thời lượng dự kiến:** ~8–9 phút (nói tốc độ vừa phải, rõ ràng, có nhấn nhá khi chỉ vào sơ đồ)

---

## Tổng quan phân bổ slide
| Slide | Nội dung | Thời lượng | Ghi chú vai trò |
| :--- | :--- | :--- | :--- |
| **1** | Trang bìa & giới thiệu nhóm | ~30 giây | Mở đầu, giới thiệu đề tài và 2 thành viên |
| **2** | Nội dung bài trình bày | ~25 giây | Điểm qua 7 phần theo đúng thứ tự mới |
| **3** | 01 · Giới thiệu & ứng dụng | ~50 giây | Nêu lý do cần SBIR và 4 ứng dụng |
| **4** | 01 · Phát biểu bài toán | ~55 giây | Không gian chung, luồng 5 bước, category-level |
| **5** | 01 · Thách thức | ~1 phút 10 giây | Chỉ vào ảnh Sketchy minh họa 5 thách thức |
| **6** | 01 · Mục tiêu và phạm vi | ~50 giây | Chốt 5 mục tiêu và giới hạn phạm vi |
| **7** | 02 · Lựa chọn của đồ án | ~45 giây | *Có sẵn lời thoại (hoặc chuyển cho thành viên còn lại nếu chia tại đây)* |
| **8** | 03 · Phương pháp 1 – Baseline | ~1 phút 45 giây | Trọng tâm: giải thích luồng tiền xử lý 2 nhánh |
| **9** | 03 · Phương pháp 1 – Chi tiết | ~1 phút 45 giây | Trọng tâm: Dense HOG (324-D), BoVW (K=1000), SPM (5000-D) |

---

## LỜI THOẠI CHI TIẾT TỪNG SLIDE

### Slide 1 — Trang bìa (~30 giây)
> **Ý chính:** Chào hỏi, giới thiệu tên đề tài, giảng viên hướng dẫn, 2 thành viên và mục tiêu buổi trình bày đề xuất.

"Kính chào thầy và các bạn. Hôm nay nhóm em xin trình bày đề xuất đồ án môn **Xử lý ảnh và Ứng dụng (CS406)** với đề tài: **Truy vấn ảnh dựa trên hình phác thảo**, tiếng Anh là *Sketch-Based Image Retrieval*, viết tắt là **SBIR**, dưới sự hướng dẫn của thầy **Cáp Phạm Đình Thăng**.

Nhóm em gồm hai thành viên là bạn **Phạm Ngô Quốc Anh** và em là **Đoàn Thái Hoàng**. Em phụ trách nhánh **xử lý ảnh truyền thống (baseline)** và hạ tầng; bạn Quốc Anh phụ trách nhánh **học sâu (CLIP + Prompt Learning)** và phân tích thí nghiệm.

Vì đây là buổi trình bày đề xuất nên nhóm sẽ tập trung vào bốn câu hỏi chính: bài toán là gì, nhóm chọn hai phương pháp nào và cơ chế ra sao, dữ liệu được chia thế nào để tránh rò rỉ, và bộ thí nghiệm sẽ chứng minh điều gì."

---

### Slide 2 — Nội dung (~25 giây)
> **Ý chính:** Lướt qua 7 mục, nhấn mạnh mạch logic: Bài toán $\rightarrow$ 2 Phương pháp $\rightarrow$ Dữ liệu & Độ đo $\rightarrow$ Thí nghiệm & Kế hoạch.

"Bài trình bày của nhóm gồm **7 phần**:
- Phần 1, em giới thiệu bài toán, các thách thức và phạm vi đồ án.
- Phần 2 là tổng quan lựa chọn hai phương pháp đại diện.
- Phần 3, em trình bày chi tiết **Phương pháp 1 – Baseline truyền thống** kết hợp Canny, HOG và Bag-of-Visual-Words.
- Phần 4, bạn Quốc Anh trình bày **Phương pháp 2** dựa trên CLIP và Prompt Learning.
- Phần 5 là bộ dữ liệu, cách phân chia zero-shot tránh rò rỉ dữ liệu và các độ đo đánh giá.
- Cuối cùng, phần 6 và 7 là thiết kế 6 thí nghiệm E1–E6 cùng kế hoạch triển khai và quản lý rủi ro."

---

### Slide 3 — 01 · Giới thiệu (~50 giây)
> **Ý chính:** Khi không có ảnh mẫu và khó tả bằng chữ, sketch là cách diễn đạt tự nhiên nhất.

"Thông thường, để tìm kiếm ảnh ta dùng từ khóa hoặc đưa vào một ảnh mẫu có sẵn (gọi là CBIR). Tuy nhiên, trong nhiều tình huống người dùng **không có ảnh mẫu**, mà lại rất khó mô tả bằng lời những chi tiết như **hình dáng, tư thế hay bố cục** của vật thể.

Lúc đó, chỉ cần **vài nét phác thảo** trên màn hình cảm ứng hoặc vẽ trên giấy là cách diễn đạt trực quan nhất. Trên slide là bốn ứng dụng thực tế tiêu biểu của SBIR:
- Trong **thương mại điện tử**: tìm giày, ghế, túi xách theo đúng kiểu dáng mong muốn khi không nhớ tên hay mã sản phẩm.
- Trong **sở hữu trí tuệ**: tra cứu nhãn hiệu hoặc kiểu dáng công nghiệp tương tự.
- Trong **pháp y, an ninh**: đối chiếu ảnh phác họa với cơ sở dữ liệu ảnh.
- Và trong **thiết kế, sáng tạo**: tìm nhanh ảnh tham khảo từ một ý tưởng phác thảo ban đầu."

---

### Slide 4 — 01 · Phát biểu bài toán (~55 giây)
> **Ý chính:** Ánh xạ cả sketch và ảnh thật vào không gian đặc trưng chung; xét bài toán mức lớp (*category-level*).

"Về mặt toán học, bài toán phát biểu như trên slide: cho một **gallery ảnh thật $G$** và một **sketch truy vấn $s$**, ta cần xây dựng hai hàm trích đặc trưng $f_S$ cho sketch và $f_P$ cho ảnh thật, sao cho khi đưa vào cùng một không gian chung, khoảng cách $d(f_S(s), f_P(p))$ nhỏ khi ảnh $p$ liên quan đến sketch $s$.

*(Chỉ tay theo sơ đồ 5 ô)* Luồng xử lý chung gồm 5 bước: **Sketch vẽ tay $\rightarrow$ Tiền xử lý $\rightarrow$ Trích đặc trưng $\rightarrow$ So khớp với toàn bộ gallery $\rightarrow$ Trả về Top-K ảnh thật** xếp theo độ tương đồng giảm dần.

Nhóm giới hạn bài toán ở mức lớp, tức **category-level SBIR**: một ảnh trả về được tính là đúng nếu **cùng lớp đối tượng** với sketch (ví dụ vẽ một con hươu cao cổ thì mọi ảnh hươu cao cổ trong gallery đều là kết quả đúng). Nhờ đó có thể đánh giá tự động và khách quan bằng **mAP, mAP@200 và Precision@K**."

---

### Slide 5 — 01 · Thách thức (~1 phút 10 giây)
> **Ý chính:** Chỉ vào ảnh minh họa từ Sketchy để giải thích 5 thách thức, đặc biệt là *domain gap*.

"SBIR khó hơn tìm kiếm ảnh thông thường vì **năm thách thức** sau:

Thứ nhất, và lớn nhất, là **khoảng cách miền (*domain gap*)**. Nhìn vào hình bên trái — đây là dữ liệu thật trong bộ Sketchy: mỗi hàng gồm 1 ảnh thật và 4 sketch do 4 người khác nhau vẽ lại từ ảnh đó. Sketch chỉ là nét đen thưa trên nền trắng, còn ảnh thật có đầy đủ màu sắc, bề mặt (*texture*), ánh sáng và chi tiết dày đặc.

Thứ hai là **tính trừu tượng và biến dạng**: cùng một đối tượng nhưng mỗi người vẽ một kiểu, tỉ lệ có thể sai lệch, chi tiết bị lược bỏ hoặc phóng đại.

Thứ ba là **nền phức tạp, khác vị trí và độ dày nét**: ảnh thật chứa nhiều đường biên từ nền không thuộc đối tượng chính, gây nhiễu rất mạnh khi so khớp hình dạng.

Thứ tư là **khả năng tổng quát hóa zero-shot**: hệ thống cần truy vấn được cả những lớp đối tượng chưa từng xuất hiện lúc huấn luyện.

Và thứ năm là **hiệu năng**: phải truy vấn nhanh trên kho ảnh hàng chục nghìn ảnh."

---

### Slide 6 — 01 · Mục tiêu và phạm vi (~50 giây)
> **Ý chính:** 5 mục tiêu cụ thể, nhấn mạnh tự cài đặt và đánh giá từ dữ liệu benchmark đến sketch tự vẽ.

"Đồ án đặt ra **năm mục tiêu**:
1. Khảo sát có hệ thống các hướng tiếp cận SBIR, từ xử lý ảnh truyền thống đến mô hình nền tảng hiện đại.
2. Cài đặt hoàn chỉnh **baseline truyền thống** dựa trên Canny + HOG + Bag-of-Visual-Words.
3. **Tự cài đặt** phương pháp hiện đại CLIP + Prompt Learning theo bài báo CVPR 2023 (mã nguồn chính thức chỉ dùng để đối chiếu kiểm chứng).
4. Đánh giá định lượng bằng mAP, P@K, kèm phân tích định tính và phân tích lỗi.
5. Kiểm thử khả năng tổng quát hóa trên bộ **sketch do nhóm tự vẽ** (cả trên canvas lẫn chụp từ giấy) và xây dựng demo hoàn chỉnh.

Về **phạm vi**: nhóm tập trung vào **category-level SBIR**, có thiết lập **zero-shot**; baseline chạy trên **CPU**, còn mô hình học sâu chạy trên **1 GPU T4 ~16 GB** trên Kaggle."

---

### Slide 7 — 02 · Lựa chọn của đồ án (~45 giây)
> **Lưu ý:** Nếu bạn Quốc Anh bắt đầu nói từ slide này, bạn chỉ cần nói câu chuyển: *"Tiếp theo xin mời bạn Quốc Anh trình bày phần lựa chọn phương pháp."* Nếu bạn nói luôn slide 7 rồi mới chuyển sang Quốc Anh ở phần CLIP (Slide 10), dùng lời thoại dưới đây:

"Từ bức tranh các hướng tiếp cận SBIR, nhóm chọn **hai phương pháp ở hai đầu phổ**, kèm **một mốc trung gian** ở giữa để đối chiếu công bằng:
- **Phương pháp 1 (Baseline truyền thống):** Canny + HOG + BoVW. Lý do chọn là phương pháp này vận dụng đầy đủ các kỹ thuật cốt lõi của môn Xử lý ảnh — từ lọc nhiễu, phát hiện biên, hình thái học, làm mảnh nét đến đặc trưng gradient và lượng tử hóa vector — chạy hoàn toàn trên CPU và không dùng nhãn lớp.
- **Mốc trung gian:** CLIP ViT-B/32 đóng băng, dùng thẳng đặc trưng có sẵn để đo xem bản thân mô hình tiền huấn luyện đã thu hẹp *domain gap* được bao nhiêu.
- **Phương pháp 2 (Hiện đại):** CLIP + Prompt Learning (Sain et al., CVPR 2023), chỉ học thêm các vector prompt và LayerNorm.

Việc có đủ 3 mốc giúp nhóm trả lời rõ ràng câu hỏi: **phần cải thiện thực sự đến từ đâu**, thay vì chỉ chạy một mô hình rồi báo con số."

---

### Slide 8 — 03 · Phương pháp 1 – Baseline truyền thống (~1 phút 45 giây)
> **Ý chính:** Giải thích tư duy cốt lõi (*đưa ảnh thật và sketch về cùng dạng bản đồ biên chuẩn hóa 256×256, nét ~3 px*), sau đó đi từng bước trên nhánh cam (ảnh thật), nhánh xanh (sketch), và chỗ hợp nhất.

"Bây giờ em xin đi sâu vào **Phương pháp 1 – Baseline truyền thống**.

Ý tưởng cốt lõi của baseline rất trực quan: vì ảnh thật và sketch khác miền quá lớn, ta không so sánh trực tiếp được, mà phải **đưa cả hai về cùng một dạng biểu diễn trung gian giống nhau** — đó là **bản đồ biên nhị phân chuẩn hóa `256×256`** (nét trắng trên nền đen, độ dày nét đồng nhất) — rồi mới trích đặc trưng hình dạng.

*(Chỉ tay vào hàng màu cam – nhánh ảnh thật)*
Ở nhánh **ảnh thật**:
1. Đầu tiên, ảnh được **resize giữ nguyên tỉ lệ** (cạnh dài nhất bằng 256) và **đệm viền trắng** thành `256×256`, rồi chuyển sang **ảnh xám**. Mục đích của bước này là cố định thang kích thước để các tham số lọc phía sau tác động đồng đều lên mọi ảnh và giảm chi phí tính toán trên CPU.
2. Tiếp theo là **lọc song phương (*Bilateral Filter*)** với `d = 9, σ = 75`. Khác với lọc Gaussian làm mờ đều cả biên, lọc song phương làm mịn *texture* bên trong vùng đồng nhất nhưng **giữ lại các biên cạnh sắc nét**.
3. Sau đó nhóm dùng **Canny ngưỡng tự động** dựa trên trung vị độ sáng $v$ của ảnh với $\sigma = 0{,}33$ ($\text{lower} = 0{,}67v$, $\text{upper} = 1{,}33v$), giúp ngưỡng tự thích nghi với ảnh sáng tối khác nhau.
4. Cuối cùng, nhóm dùng **lọc thành phần liên thông** (8 hướng, giữ các cụm có diện tích $\ge 20$ pixel) để loại các mảnh biên vụn từ nền cỏ, lá cây; rồi **cắt theo khung bao (*bounding box*) + 10% lề và resize-pad lại về `256×256` nền đen** để chuẩn hóa kích thước và vị trí vật thể.

*(Chỉ tay vào hàng màu xanh – nhánh sketch)*
Ở nhánh **sketch**, ảnh sạch hơn nên chỉ cần: **nhị phân hóa Otsu** đảo màu (nét trắng, nền đen), **crop bounding box + 10% và resize-pad về `256×256`**, rồi dùng thuật toán **làm mảnh nét Zhang–Suen** để ép mọi nét vẽ dày mỏng khác nhau về **khung xương rộng 1 pixel** — tương đương độ mảnh của biên Canny.

*(Chỉ tay vào ô màu xanh đậm bên phải)*
Hai nhánh gặp nhau ở bước **giãn nét `3×3`**. Việc giãn nét từ 1 pixel lên khoảng 3 pixel giúp tạo **dung sai vị trí**, để những nét bị lệch nhẹ vài pixel giữa ảnh thật và sketch vẫn khớp được khi tính gradient ở bước sau."

---

### Slide 9 — 03 · Phương pháp 1 – Chi tiết (~1 phút 45 giây)
> **Ý chính:** Giải thích rõ 3 bước từ bản đồ nét `256×256` $\rightarrow$ `324-D` $\rightarrow$ `K=1000` $\rightarrow$ `5000-D` $\rightarrow$ Cosine.

"Từ ảnh biên chuẩn hóa `256×256`, quy trình trích đặc trưng và so khớp đi qua **3 bước**:

**Bước 1 — Dense HOG (`324-D`):**
Thay vì dùng HOG toàn ảnh vốn bị khóa cứng theo tọa độ pixel, hay dò điểm góc vốn kém ổn định trên nét vẽ đơn giản, nhóm trượt cửa sổ **`32×32` pixel với bước nhảy `8` pixel** phủ dày đặc khắp ảnh `256×256` (tạo lưới $29 \times 29 = 841$ vị trí).
- Trong mỗi cửa sổ `32×32`, chia thành các `cell 8×8` (tức lưới $4\times 4$ cell), mỗi cell tính histogram **9 hướng gradient** ($0^\circ\text{–}180^\circ$). Gom `2×2` cell thành 1 `block` chuẩn hóa **L2-Hys**, trượt được $3\times 3 = 9$ block. Tổng cộng mỗi patch cho vector $9 \times 4 \times 9 = \mathbf{324}$ **chiều**.
- Các patch trống có **dưới 2% điểm biên** được loại bỏ để tránh tạo nhiễu toàn số 0 cho bước gom cụm sau.

**Bước 2 — Bag-of-Visual-Words (`K = 1000`):**
Nhóm lấy mẫu **200–500 nghìn descriptor `324-D`** chỉ từ **các lớp seen** (tuyệt đối không dùng lớp unseen), chạy **MiniBatch k-means** với $K = 1000$ tâm cụm để xây dựng *từ điển thị giác* gồm 1000 "mảnh hình dạng chuẩn".
- Với mỗi ảnh, từng patch `324-D` được **gán cứng** vào từ thị giác gần nhất để lập histogram tần suất (`TF`), rồi nhân với trọng số **IDF** nhằm giảm ảnh hưởng của những nét thẳng phổ thông xuất hiện ở mọi ảnh.

**Bước 3 — Spatial Pyramid và so khớp (`5000-D`):**
Vì BoVW thuần làm mất thông tin vị trí (không phân biệt nét ở trên hay dưới), nhóm dùng **Spatial Pyramid 2 mức**:
- Mức **`1×1`** (1 vùng toàn ảnh) + Mức **`2×2`** (4 vùng góc phần tư `128×128`), gom các patch rơi vào từng ô để tính **5 histogram `1000-D`**.
- Nối 5 histogram lại được vector **`5000` chiều** — vừa giữ được bố cục tổng thể, vừa đủ mềm dẻo khi người dùng vẽ hơi lệch tay.
- Cuối cùng áp dụng **lấy căn bậc hai** (giảm hiện tượng một nét lặp quá nhiều lần lấn át toàn bộ vector) và **chuẩn hóa L2** về vector đơn vị, nhờ đó độ tương đồng **Cosine** quy về một phép **tích vô hướng** cực nhanh trên hàng chục nghìn ảnh.

Theo tài liệu tham khảo, các đặc trưng thủ công thường đạt mAP khoảng **0,1–0,2** trên Sketchy — đủ làm **mốc baseline truyền thống** để đo mức cải thiện của phương pháp học sâu ở phần tiếp theo. Xin mời bạn Quốc Anh trình bày Phương pháp 2."

---

## BỘ CÂU HỎI PHẢN BIỆN & CÂU TRẢ LỜI CHUẨN (Q&A)

### A. Nhóm câu hỏi về Tiền xử lý (Slide 8)

**1. Thầy/cô hỏi: *"Nhánh ảnh thật ở đầu đã `resize 256` rồi, sau khi `crop bbox` lại `resize 256` nữa. Vậy bước `resize 256` ở đầu có thừa không?"***
> **Trả lời:** Dạ không thừa ạ. Bước resize lần 1 ở đầu dùng để **cố định thang kích thước pixel** cho hai tham số nhạy độ phân giải là cửa sổ lọc song phương (`d = 9` pixel) và ngưỡng lọc thành phần liên thông (`min_area = 20` pixel), đồng thời giảm tốc độ chạy Bilateral Filter trên CPU hàng chục lần so với chạy trên ảnh gốc độ phân giải cao. Còn lần resize thứ 2 bên trong `crop_bbox_pad` dùng để **chuẩn hóa kích thước vật thể** chiếm trọn khung `256×256` sau khi đã cắt bỏ phần nền thừa. (Còn nhánh sketch không dùng `d = 9` hay `min_area = 20`, chỉ dùng Otsu dựa trên phân bố cường độ sáng nên chỉ cần resize một lần sau khi crop bbox).

**2. Thầy/cô hỏi: *"Tại sao phải đệm (padding) thành 256×256 mà không kéo giãn (stretch) thẳng thành 256×256? Và đệm bằng giá trị pixel nào?"***
> **Trả lời:**
> - Nếu kéo giãn thẳng thì vật thể bị méo tỉ lệ (ví dụ hình tròn thành hình bầu dục), làm sai góc gradient trong HOG. Resize giữ tỉ lệ rồi **pad đều hai bên** giúp giữ nguyên hình dáng mà vẫn đảm bảo tọa độ `256×256` cố định cho lưới `2×2` (`128×128`) của Spatial Pyramid và cửa sổ `32×32` của HOG.
> - Về màu đệm: lúc đầu nhánh ảnh thật (ảnh xám) đệm màu **trắng (`255`)**; còn sau khi đã chuyển sang ảnh biên / sketch nhị phân (quy ước **nét = `255`, nền = `0`**) thì cả hai nhánh đều đệm màu **đen (`0`)** để vùng đệm là nền trống hoàn toàn, không đánh lừa bộ lọc patch trống của HOG.

**3. Thầy/cô hỏi: *"Tại sao dùng Bilateral Filter mà không dùng Gaussian Blur?"***
> **Trả lời:** Dạ Gaussian Blur chỉ tính trọng số theo khoảng cách không gian nên làm mờ cả texture lẫn đường biên chính của vật thể. **Bilateral Filter** nhân thêm trọng số theo **chênh lệch cường độ sáng** (`sigmaColor = 75`), nên chỉ làm mịn nhiễu/texture trong các vùng đồng màu mà **bảo toàn được biên sắc nét** cho bước Canny phía sau.

**4. Thầy/cô hỏi: *"Auto-Canny hoạt động thế nào và tại sao không chọn cứng một cặp ngưỡng?"***
> **Trả lời:** Vì ảnh thật trong bộ Sketchy và Flickr15K có độ sáng và độ tương phản rất khác nhau. Auto-Canny lấy **trung vị độ sáng $v$** của ảnh và đặt $\text{lower} = (1-\sigma)v$, $\text{upper} = (1+\sigma)v$ với $\sigma = 0{,}33$. Nhờ vậy ngưỡng tự điều chỉnh theo từng ảnh thay vì bị mất biên ở ảnh tối hoặc nhiễu biên ở ảnh sáng gắt.

**5. Thầy/cô hỏi: *"Connected Components Filtering chạy cụ thể thế nào? Sao không dùng phép mở hình thái học (`Opening` = co rồi giãn) để xóa nhiễu?"***
> **Trả lời:**
> - `cv2.connectedComponentsWithStats` quét ảnh biên nhị phân theo **8 hướng liên thông** (để các nét chéo/cong không bị đứt đoạn), đếm số pixel (`CC_STAT_AREA`) của từng cụm nét rời rạc, và loại bỏ mọi cụm có diện tích **dưới 20 pixel**. Điều này vừa xóa nhiễu nền, vừa ngăn đốm nhiễu ở góc ảnh làm kéo lệch `bounding box`.
> - Nhóm **không dùng `Opening` (`erode` $\rightarrow$ `dilate`)** vì biên đầu ra của Canny chỉ dày **1 pixel**; nếu chạy `erode` thì **toàn bộ biên thật của vật thể cũng bị xóa sạch**. Lọc theo diện tích thành phần liên thông giữ nguyên các đường biên thật dài mảnh và chỉ loại các đoạn ngắn rời rạc.

**6. Thầy/cô hỏi: *"Tại sao nhánh sketch phải làm mảnh Zhang–Suen, rồi cả hai nhánh lại giãn nét 3×3?"***
> **Trả lời:** Sketch do nhiều người vẽ bằng bút dày/mỏng khác nhau, làm mảnh Zhang–Suen đưa mọi nét về chuẩn **1 pixel** giống hệt biên Canny. Sau đó bước **giãn nét `3×3`** đưa cả hai về độ dày ~3 pixel để tạo **dung sai không gian**: khi sketch và biên ảnh thật lệch nhẹ 1–2 pixel thì vùng gradient vẫn giao nhau và khớp được.

---

### B. Nhóm câu hỏi về Dense HOG, BoVW & Spatial Pyramid (Slide 9)

**7. Thầy/cô hỏi: *"Tại sao dùng Dense HOG mà không dùng HOG thường (Global HOG) hay trích đặc trưng tại keypoint như SIFT?"***
> **Trả lời:**
> - **So với HOG thường (Global HOG):** Nếu tính 1 vector HOG phủ toàn ảnh `256×256` thì chiều rất lớn (>34 nghìn chiều) và bị **khóa cứng theo từng ô tọa độ nhỏ** — người dùng vẽ tay hơi lệch vị trí hoặc sai tỉ lệ một chút là độ tương đồng tụt mạnh.
> - **So với SIFT/keypoint:** Ảnh sketch và edge map là nét mảnh trắng-đen rất trơn, ít góc cạnh texture nên thuật toán dò keypoint bắt được rất ít điểm ổn định.
> - **Dense HOG** trượt đều cửa sổ `32×32` (bước `8` px) giúp phủ trọn mọi đường nét, rồi gom bằng BoVW + Spatial Pyramid để **chịu được xê dịch và biến dạng của nét vẽ tay**.

**8. Thầy/cô hỏi: *"Con số 324 chiều của Dense HOG tính ra từ đâu? Tại sao bỏ patch dưới 2% điểm biên?"***
> **Trả lời:** Một cửa sổ `32×32` chia thành $4 \times 4$ `cell 8×8`. Mỗi `block 2×2` cell trượt mỗi lần 1 cell (`8` px) nên có $3 \times 3 = 9$ block. Mỗi block có $4 \text{ cell} \times 9 \text{ hướng} = 36$ giá trị $\rightarrow 9 \times 36 = \mathbf{324\text{ chiều}}$. Nhóm bỏ patch có $< 2\%$ điểm biên (dưới ~21 pixel trắng) vì các ô nền đen trống rỗng chỉ cho vector toàn số `0`, nếu giữ lại sẽ làm hỏng tâm cụm k-means và loãng histogram.

**9. Thầy/cô hỏi: *"Khi xây dựng codebook k-means có dùng thông tin vị trí `(x, y)` không? Vậy thông tin không gian đến từ đâu?"***
> **Trả lời:** Dạ **không** ạ. Khi `fit` MiniBatchKMeans, codebook chỉ nhận các vector `324-D` (không kèm tọa độ), để học một **từ điển các mảnh hình dạng bất biến theo vị trí** (một đường cong tròn ở trên hay ở dưới đều dùng chung 1 từ thị giác, không lãng phí dung lượng codebook). Thông tin vị trí được đưa vào ở bước **Spatial Pyramid**: giữ nguyên tọa độ tâm `(x, y)` của mỗi patch để phân vào 5 vùng (`1×1` toàn ảnh và 4 ô `128×128` của lưới `2×2`). Khi nối 5 histogram thành `5000-D`, **chính vị trí chỉ số (index) trong vector** (ví dụ `1000–1999` là góc trên-trái, `3000–3999` là góc dưới-trái) đã mã hóa bố cục không gian.

**10. Thầy/cô hỏi: *"Tại sao giữ cả mức `1×1` lẫn `2×2` (5000-D) mà không chỉ giữ `2×2` (4000-D) hoặc chia thêm `4×4`?"***
> **Trả lời:**
> - Nếu bỏ `1×1`, một chi tiết nằm sát đường chia `128` (ví dụ `y = 126` ở ảnh thật vs `y = 130` ở sketch) sẽ rơi sang 2 ô khác nhau và mất khớp. Giữ thêm tầng `1×1` đóng vai trò "lớp đệm" toàn ảnh để vẫn khớp được khi lệch nhẹ qua ranh giới.
> - Không chia tiếp `4×4` vì sẽ đẩy vector lên $21 \times 1000 = 21.000$ chiều (nặng gấp 4 lần) và ô `64×64` quá nhỏ, quá khắt khe với nét vẽ tay tự do.

**11. Thầy/cô hỏi: *"Trong TF-IDF và chuẩn hóa, chỉ số `TF` nằm ở đâu? Và sao lại lấy căn bậc hai rồi chuẩn hóa L2?"***
> **Trả lời:**
> - **`TF(k)`** chính là số lần đếm của từ thị giác thứ $k$ trong histogram của vùng đang xét (`np.histogram`), còn **`IDF`** giảm trọng số các nét thẳng quá phổ biến xuất hiện ở mọi ảnh.
> - **Căn bậc hai ($\text{sign}(v)\sqrt{|v|}$)** để nén hiện tượng *burstiness* (một nét lặp lại dày đặc như hàng rào hay lông chim lấn át các nét khác).
> - **Chuẩn hóa L2** đưa vector về độ dài `1` để ảnh nhiều nét và sketch ít nét so khớp công bằng, đồng thời giúp **Cosine similarity** trở thành đúng một phép **tích vô hướng** cực nhanh.

**12. Thầy/cô hỏi: *"Baseline cổ điển chỉ đạt mAP khoảng 0,1–0,2, vậy đóng góp của nó cho đồ án là gì?"***
> **Trả lời:** Thứ nhất, nó giúp nhóm kiểm chứng trực tiếp **mức độ khó của *domain gap*** khi chỉ dùng hình dạng cấp thấp không có ngữ nghĩa. Thứ hai, nó tạo **mốc so sánh chuẩn** để lượng hóa chính xác phần cải thiện của CLIP đóng băng (E2) và CLIP + Prompt Learning (E4). Thứ ba, baseline vận dụng đầy đủ kiến thức xử lý ảnh truyền thống của môn học, dễ trực quan hóa từng bước trung gian và chạy nhẹ trên CPU.
