# Kịch bản thuyết trình chi tiết · Slide 1 → 16 (Từ mở đầu đến hết Baseline E1)

**File trình chiếu:** [SBIR – Trình bày đầy đủ CS406.pptx](file:///home/hoang/Downloads/download/CS406/DoAn/docs/SBIR%20%E2%80%93%20Tr%C3%ACnh%20b%C3%A0y%20%C4%91%E1%BA%A7y%20%C4%91%E1%BB%A7%20CS406.pptx) (bản 34 slide)  
**Người trình bày:** Đoàn Thái Hoàng – 23520514 (Slide 1 → Slide 16, sau đó chuyển sang Phạm Ngô Quốc Anh ở Slide 17)  
**Thời lượng thực tế:** ~14–16 phút (nói tự nhiên, có nhịp nghỉ, chỉ rõ vào từng sơ đồ/ví dụ)

> **Mẹo khi nói:** Chữ *in nghiêng trong ngoặc* là gợi ý chỉ chuột hoặc ngắt nghỉ, **không** đọc thành tiếng. Khi trình bày, không cần đọc thuộc từng chữ — chỉ cần giữ đúng mạch ví dụ và các con số chốt.

---

## Bảng phân bổ thời gian

| Slide | Phần | Nội dung chính | Thời lượng |
| :---: | :--- | :--- | :---: |
| **1** | Bìa | Chào hỏi, giới thiệu đề tài & nhóm | ~30 giây |
| **2** | Nội dung | Giới thiệu mạch 9 phần & phân công trình bày | ~25 giây |
| **3** | 01 · Giới thiệu | Vì sao cần SBIR & 4 ứng dụng đời thực | ~50 giây |
| **4** | 01 · Giới thiệu | Phát biểu bài toán, Input/Output/Đánh giá, trực giác Cosine | ~1 phút 10 giây |
| **5** | 01 · Giới thiệu | 5 thách thức cốt lõi của SBIR | ~1 phút |
| **6** | 01 · Giới thiệu | 5 mục tiêu & ranh giới phạm vi đồ án | ~45 giây |
| **7** | 02 · Dữ liệu | Sketchy Extended & Flickr15K | ~55 giây |
| **8** | 02 · Dữ liệu | Chia zero-shot & cách nhóm chặn rò rỉ dữ liệu | ~1 phút 10 giây |
| **9** | 02 · Dữ liệu | P@K, AP, mAP, mAP@200 (kèm ví dụ tính nhẩm nhanh) | ~1 phút 20 giây |
| **10** | 03 · Tổng quan | Bức tranh 2 phương pháp chính & mốc trung gian | ~45 giây |
| **11** | 04 · Phương pháp | Nhìn toàn cảnh pipeline truyền thống E1 | ~45 giây |
| **12** | 04 · Phương pháp | Tiền xử lý ảnh thật & hình vẽ về bản đồ nét 256×256 | ~1 phút 40 giây |
| **13** | 04 · Phương pháp | Tóm tắt 3 bước: 324-D → 1000 từ → 5000-D | ~35 giây |
| **14** | 04 · Phương pháp | Chi tiết Bước 1: Dense HOG (324 chiều) | ~1 phút 40 giây |
| **15** | 04 · Phương pháp | Chi tiết Bước 2: Túi từ thị giác BoVW + TF-IDF (1000 chiều) | ~1 phút 40 giây |
| **16** | 04 · Phương pháp | Chi tiết Bước 3: Spatial Pyramid (5000-D) & Cosine | ~1 phút 35 giây |

---

## Lời nói chi tiết từng slide

### Slide 1 · Trang bìa (~30 giây)
Em chào thầy và các bạn. Hôm nay nhóm em xin báo cáo đồ án môn CS406 – Xử lý ảnh và Ứng dụng, với đề tài **"Truy vấn ảnh dựa trên hình phác thảo"**, tiếng Anh là **Sketch-Based Image Retrieval**, viết tắt là **SBIR**.

Nói một cách ngắn gọn nhất thì: người dùng chỉ cần vẽ nguệch ngoạc vài nét tay, hệ thống sẽ tự động tìm trong kho những bức ảnh thật có cùng loại đối tượng với hình vẽ đó.

Nhóm em có hai thành viên là bạn **Phạm Ngô Quốc Anh** và em là **Đoàn Thái Hoàng**. Đồ án này được thực hiện dưới sự hướng dẫn của thầy **Cáp Phạm Đình Thăng**.

---

### Slide 2 · Nội dung (~25 giây)
Bài báo cáo của nhóm em đi theo 9 phần như trên màn hình. Em sẽ trình bày phần đầu — từ **giới thiệu bài toán, dữ liệu, độ đo**, cho tới **hết phương pháp xử lý ảnh truyền thống E1**, giải thích kỹ từng bước làm sao từ một bức ảnh biến được thành vector để so khớp.

Sau đó bạn Quốc Anh sẽ tiếp tục với hướng hiện đại dùng CLIP, toàn bộ thí nghiệm so sánh, phân tích lỗi, phần demo vẽ trực tiếp và kết luận.

---

### Slide 3 · Khi không có ảnh mẫu, vài nét vẽ là đủ để tìm (~50 giây)
Bình thường khi muốn tìm ảnh, hầu hết chúng ta đều có 2 cách: một là gõ từ khóa vào Google, hai là tải lên một bức ảnh mẫu có sẵn.

Nhưng trong thực tế có rất nhiều lúc mình **nhớ rõ hình dáng** thứ mình cần trong đầu, mà lại không biết nó tên gì để gõ, cũng chẳng có ảnh sẵn để chụp. Lúc đó, cầm bút hoặc kéo chuột vẽ vài nét chính là cách "hỏi" hệ thống tự nhiên nhất.

*(Chỉ sang 4 ô ứng dụng bên phải)*  
Vì lý do đó mà SBIR xuất hiện trong khá nhiều bài toán thực tế: trên **thương mại điện tử** để tìm món đồ theo kiểu dáng; trong **sở hữu trí tuệ** để rà soát xem logo hay kiểu dáng công nghiệp mới có bị trùng không; trong **an ninh** để đối chiếu phác họa nhận dạng; và trong **thiết kế** để dân thiết kế tìm nhanh ảnh tham khảo từ một bản vẽ nháp ban đầu.

---

### Slide 4 · Đưa hình vẽ và ảnh thật về một không gian chung (~1 phút 10 giây)
Bây giờ em đi vào phát biểu bài toán một cách chặt chẽ hơn một chút.

Giả sử mình có một kho ảnh thật gồm $N$ bức ảnh, ký hiệu là **gallery $G = \{p_1, \dots, p_N\}$**, và người dùng đưa vào một **hình vẽ truy vấn $s$**. Rõ ràng ảnh thật và hình vẽ không thể lấy pixel trừ trực tiếp cho nhau được.

Thế nên mình cần xây dựng hai hàm biến đổi: $f_S$ dành cho hình vẽ và $f_P$ dành cho ảnh thật, sao cho **cả hai đều biến đầu vào thành một vector nằm trong cùng một không gian**. Khi đó, ảnh $p$ nào cùng loại với hình vẽ $s$ thì hai vector $f_S(s)$ và $f_P(p)$ phải nằm càng gần nhau càng tốt.

*(Chỉ vào luồng 5 bước)*  
Khi hệ thống chạy, hình vẽ tay đi qua tiền xử lý, trích đặc trưng, đem so với toàn bộ kho ảnh, rồi xếp hạng để lấy ra **Top-K ảnh** giống nhất.

*(Chỉ vào công thức xanh ở giữa)*  
Ở đây độ giống nhau được đo bằng **độ tương đồng cosine**. Khi mình đã chuẩn hóa độ dài của cả hai vector về bằng 1 rồi, thì công thức cosine rút gọn lại chỉ còn đúng **phép tích vô hướng** $\langle f_S(s), f_P(p) \rangle$ thôi — cực kỳ nhanh khi phải so với hàng chục nghìn ảnh.

*(Lướt nhanh 3 thẻ bên dưới)*  
Tóm lại: **Input** là 1 hình vẽ tay cộng với kho ảnh $G$; **Output** là top-K ảnh xếp giảm dần theo điểm cosine; và nhóm đánh giá đúng/sai ở mức **lớp** (*category-level*), nghĩa là cứ cùng lớp với hình vẽ — ví dụ vẽ con hươu ra ảnh con hươu — là tính đúng.

---

### Slide 5 · Năm thách thức của SBIR (~1 phút)
Nghe thì có vẻ gọn, nhưng khi bắt tay vào làm thì SBIR vướng đúng 5 bài toán khó:

1. **Đầu tiên là khoảng cách miền:** Một bên là vài nét đen trơn trên nền trắng tinh, một bên là ảnh chụp đủ màu sắc, ánh sáng, đổ bóng. Hai miền dữ liệu khác nhau một trời một vực.
2. **Thứ hai là nét vẽ rất trừu tượng:** *(Chỉ vào 2 hình nhỏ ở ô số 2)* Hai hình này lấy trực tiếp từ bộ dữ liệu thật đấy ạ — một con dơi và một cái kéo. Mỗi người vẽ một kiểu, có người vẽ thiếu nét, nên nhiều khi chính mắt người nhìn còn phải đoán.
3. **Thứ ba là nền phức tạp, khác cỡ và độ dày nét:** Khi mình lấy biên từ ảnh thật, cây cối hay đồ vật phía sau cũng tạo ra hàng loạt đường biên giả, gây nhiễu rất mạnh lúc so khớp hình dạng.
4. **Thứ tư là lớp chưa từng học:** Khi kiểm thử, hệ thống phải tìm được cả những con vật hay đồ vật **chưa từng xuất hiện trong tập train** — tức là bài toán *zero-shot*.
5. **Cuối cùng là tốc độ:** Với kho thật hàng chục nghìn ảnh, việc so khớp phải chạy tính bằng mili-giây trên CPU thì mới dùng được thực tế.

---

### Slide 6 · Mục tiêu và phạm vi (~45 giây)
Từ 5 thách thức đó, nhóm em đặt ra 5 mục tiêu rất rõ ràng để kiểm chứng xem **cải thiện thực sự đến từ đâu**:

Một là tự cài đặt một phương pháp xử lý ảnh truyền thống để làm mốc so sánh. Hai là tự cài đặt một phương pháp hiện đại dùng mô hình nền tảng. Ba là đặt cả hai lên **cùng một quy trình đánh giá**, trên cùng các lớp chưa từng học. Bốn là mổ xẻ xem chúng đúng ở đâu và hay nhầm ở đâu. Và năm là tự vẽ một bộ ảnh thật để test thực tế và dựng demo chạy bằng mô hình thật.

*(Chỉ sang cột phải)*  
Để đồ án đi sâu và chắc, nhóm em giới hạn phạm vi ở tìm kiếm **mức lớp** và thiết lập **zero-shot**. Nhóm không đi sang *fine-grained* (tìm đúng 1 cá thể cụ thể như chiếc giày có đúng đường chỉ đó), không làm sketch cả khung cảnh hay video/3D, và cũng không huấn luyện lại toàn bộ mô hình CLIP từ đầu.

---

### Slide 7 · Hai bộ dữ liệu, hai vai trò (~55 giây)
Về dữ liệu, nhóm em dùng hai bộ chuẩn với hai vai trò tách biệt rõ ràng:

- **Sketchy Extended** là bộ chính, gồm **125 lớp**, **73.002 ảnh thật** và **75.481 hình vẽ**. Điểm thú vị của bộ này là người tham gia được xem một bức ảnh thật vài giây rồi ảnh bị ẩn đi, họ phải **vẽ lại theo trí nhớ**. Nên trung bình mỗi ảnh gốc có khoảng 6 hình vẽ với mức độ chi tiết khác nhau — rất sát với tình huống người dùng thật nhớ gì vẽ nấy.
- **Flickr15K** thì nhóm **không hề đụng vào lúc huấn luyện**. Nó chỉ dùng để kiểm tra xem mô hình có tổng quát hóa sang bộ dữ liệu khác được hay không. Bộ này có **33 lớp hình dạng**, **14.660 ảnh** (trong đó có cả 159 ảnh không nhãn giữ làm ảnh nhiễu cho sát thực tế) và **330 hình vẽ**.

---

### Slide 8 · Kiểm tra trên 21 lớp mô hình chưa từng học (~1 phút 10 giây)
Ở slide này em muốn nhấn mạnh một điểm mà nhóm làm rất kỹ: **chống rò rỉ dữ liệu**.

Nếu mình chia ngẫu nhiên theo ảnh thì mô hình đã nhìn thấy cùng một lớp — thậm chí cùng một con vật — ở cả train lẫn test rồi, điểm số sẽ cao ảo. Nên nhóm **chia hẳn theo lớp**, và chia ngay từ bước đầu tiên trước mọi thao tác tiền xử lý:
- **94 lớp** để huấn luyện (khoảng 56.500 ảnh và 56.600 hình vẽ).
- **10 lớp** làm validation để chọn epoch tốt nhất và chọn siêu tham số.
- **21 lớp** còn lại giữ kín hoàn toàn làm tập test (10.453 ảnh và 12.694 hình vẽ).

*(Dừng nhẹ, chỉ xuống 2 dòng chú thích dưới)*  
Nói cụ thể là: không có lớp nào và không có cặp ảnh – hình vẽ nào được phép nằm ở hai tập. Với phương pháp truyền thống E1, từ điển k-means và trọng số IDF **chỉ học trên 94 lớp train**. Còn với phương pháp hiện đại dùng CLIP, đến cả **tên chữ** của 21 lớp test cũng không xuất hiện trong hàm loss phân loại. Mọi quyết định về cấu hình đều chỉ dựa trên train và validation.

---

### Slide 9 · Độ đo: ảnh đúng có được xếp lên đầu không (~1 phút 20 giây)
Vì SBIR là bài toán xếp hạng kết quả, mình không dùng accuracy thông thường mà dùng 4 độ đo chuyên cho truy xuất:

- *(Chỉ công thức 1)* **P@K** là tỉ lệ ảnh đúng trong $K$ kết quả đầu. Ví dụ người dùng nhìn 10 ảnh đầu (**P@10**), có 7 ảnh đúng thì P@10 = 0,7. Độ đo này rất dễ hiểu vì người dùng thường chỉ xem trang đầu.
- *(Chỉ công thức 2)* **AP** (*Average Precision*) xét kỹ hơn về **thứ tự**. Ví dụ trong top-5, nếu ảnh đúng nằm ở hạng 1 và hạng 2 thì điểm AP cao hơn nhiều so với việc ảnh đúng tụt xuống tận hạng 4 và hạng 5. Nói nôm na là ảnh đúng càng nằm trên đầu thì điểm càng cao.
- *(Chỉ công thức 3)* **mAP** đơn giản là lấy trung bình cộng AP trên tất cả $Q$ truy vấn.
- *(Chỉ công thức 4 màu xanh)* Và **mAP@200** là **độ đo chính** của đồ án. Nó xét 200 ảnh đầu và **chia cho $\min(R, 200)$**, với $R$ là tổng số ảnh cùng lớp có trong kho. Nhờ chia như vậy mà một truy vấn chỉ đạt điểm 1 khi **thực sự** đẩy toàn bộ $\min(R, 200)$ ảnh đúng lên đầu — tránh bị ảo giác điểm cao như khi chỉ chia cho số ảnh đúng tìm thấy. Nhóm chọn mAP@200 để đối chiếu công bằng được với các bài báo zero-shot khác trên Sketchy.

Ngoài ra nhóm có đo thêm **MRR** (để xem ảnh đúng đầu tiên xuất hiện ở hạng mấy) cùng tốc độ và dung lượng bộ nhớ.

---

### Slide 10 · Hai phương pháp chính (~45 giây)
Nhìn tổng quan thì đồ án của nhóm đi theo một bậc thang rõ ràng:
- Đầu tiên là **Phương pháp 1 · Baseline (E1)**: kết hợp **Canny + HOG + BoVW** — dùng trọn bộ kỹ thuật xử lý ảnh truyền thống đã học trong môn.
- Ở giữa là mốc trung gian: **CLIP ViT-B/32 đóng băng**, lấy thẳng đặc trưng tiền huấn luyện mà không học thêm gì.
- Và **Phương pháp 2 · Hiện đại**: **CLIP + Prompt Learning**, tham khảo từ bài báo *"CLIP for All Things Zero-Shot Sketch-Based Image Retrieval, Fine-Grained or Not"* của Sain và cộng sự tại CVPR 2023. Ý tưởng là giữ nguyên trọng số CLIP, chỉ học một lượng rất nhỏ prompt và LayerNorm.

Ngay bây giờ em sẽ đi sâu vào **phương pháp truyền thống E1** — xem từ một bức ảnh thật và một hình vẽ tay, từng bước một nó đi qua những gì để ra được vector cuối cùng.

---

### Slide 11 · Sơ đồ tổng thể pipeline E1 (~45 giây)
Đây là toàn cảnh luồng xử lý của E1. Triết lý của nó rất trực tiếp: *vì ảnh thật và hình vẽ khác miền quá xa, nên trước hết ta phải biến ảnh thật thành một bản đồ nét đen trắng nhìn giống như hình vẽ*.

*(Chỉ theo nhánh trên rồi nhánh dưới)*  
- **Nhánh ảnh thật** đi qua: ảnh xám → lọc song phương → dò biên Auto Canny → lọc mảnh nhiễu liên thông → cắt sát khung bao & resize `256×256` → giãn nét `3×3`.
- **Nhánh hình vẽ** đi qua: nhị phân hóa Otsu → cắt sát & resize `256×256` → làm mảnh nét Zhang–Suen → giãn nét `3×3`.

Đến điểm này cả hai đã về chung một định dạng `256×256`, rồi mới cùng đi qua 3 bước trích đặc trưng là **Dense HOG**, **BoVW**, và **TF-IDF + Spatial Pyramid** để ra vector `5000` chiều và tính **Cosine**.

---

### Slide 12 · Truyền thống: đưa ảnh thật về dạng nét giống hình vẽ (~1 phút 40 giây)
Để dễ hình dung, mọi người nhìn vào ví dụ thực tế con hươu cao cổ trên slide.

*(Chỉ hàng trên từ trái sang phải)*  
Ở **nhánh ảnh thật**:
1. Đầu tiên chuyển về ảnh xám, rồi dùng **lọc song phương (Bilateral Filter)** với `d=9, sigmaColor=75, sigmaSpace=75`. Tại sao không dùng lọc Gaussian thường? Vì Gaussian chỉ làm mờ theo khoảng cách, nó sẽ làm nhòe luôn cả đường viền con hươu. Còn lọc song phương có thêm trọng số theo **độ chênh màu**: vùng nền/vân cỏ gần giống màu nhau thì được làm mịn phẳng, còn ngay ranh giới con hươu với nền (chênh sáng mạnh) thì **giữ sắc nét**.
2. Tiếp theo là **Auto Canny**. Thay vì đoán mò ngưỡng cố định cho cả 73 nghìn ảnh (ảnh tối sẽ mất sạch nét, ảnh sáng lại rối mù), nhóm lấy trung vị độ sáng ảnh $v$ rồi đặt ngưỡng dưới và trên là $(1 \pm 0{,}33)v$ — tự thích ứng theo từng ảnh.
3. Sau Canny vẫn còn nhiều chấm nhiễu li ti ngoài nền, nên nhóm dùng **thành phần liên thông** (`connectedComponentsWithStats`) xóa hết các đốm có diện tích dưới **20 pixel**.
4. Cuối cùng, nhóm tìm khung bao quanh các nét còn lại, chừa thêm viền **10%**, resize về **`256×256`** để vật thể luôn nằm gọn giữa ảnh cùng một tỉ lệ, rồi giãn nét bằng kernel **`3×3`**.

*(Chỉ hàng dưới)*  
Ở **nhánh hình vẽ**, vì nét bút mỗi người vẽ dày mỏng rất khác nhau, nhóm dùng **Otsu** tự tách nét khỏi nền trắng, cắt sát resize `256×256`, rồi dùng thuật toán **Zhang–Suen** làm mảnh mọi nét về chuẩn đúng **1 pixel**. Sau đó cũng giãn nét **`3×3`** y như nhánh ảnh thật.

Kết quả cuối slide: từ hai thứ rất khác nhau, giờ ta có **hai bản đồ nét cùng cỡ `256×256` và cùng độ dày nét**.

---

### Slide 13 · Truyền thống: từ nét vẽ đến vector 5000 chiều (~35 giây)
Có bản đồ nét `256×256` rồi, giờ làm sao biến nó thành dãy số để máy tính nhân cosine được? Nhóm em đi qua đúng 3 bước:
- **Bước 1 — Dense HOG:** cắt ảnh thành nhiều cửa sổ nhỏ và mô tả hướng nét của từng cửa sổ thành **324 chiều**.
- **Bước 2 — Túi từ thị giác (BoVW):** gom tất cả về một bộ từ điển chung gồm **1000 “từ thị giác”**.
- **Bước 3 — Spatial Pyramid:** thêm thông tin vị trí không gian, ghép thành **vector 5000 chiều** rồi tính cosine.

Để mọi người hình dung rõ nhất con số đi qua từng bước như thế nào, em xin đi minh họa chi tiết từng bước ở 3 slide tiếp theo.

---

### Slide 14 · Bước 1 · Dense HOG: từ ảnh nét thành các vector 324 chiều (~1 phút 40 giây)
*(Chỉ lần lượt qua 3 khung 1A → 1B → 1C)*

Nhìn vào khung **1A**: trên bức ảnh nét con hươu `256×256`, mình không dùng bộ dò điểm góc kiểu SIFT hay ORB — vì hình vẽ tay rất thưa, nhiều mảng trắng và đường cong trơn nên SIFT bắt được rất ít điểm. Thay vào đó, nhóm dùng **Dense HOG**, nghĩa là quét đều một cửa sổ vuông **`32×32` pixel** khắp ảnh, mỗi lần nhích **`8` pixel**.

Mọi người nhẩm nhanh: chiều ngang $(256 - 32)/8 + 1 = 29$ vị trí, chiều dọc cũng 29, vậy tối đa có **`29 × 29 = 841` cửa sổ**. Với những cửa sổ nằm ở vùng trắng trơn như ô màu xám góc trên trái (ít hơn **2%** điểm nét, tức chưa tới 20 pixel nét), mình vứt bỏ ngay để không làm nhiễu. Còn ô nào giữ lại — ví dụ ô màu cam ngay cổ hươu — mình sẽ lưu kèm **tọa độ tâm `(x, y)`** để lát nữa dùng ở Bước 3.

Giờ phóng to đúng 1 cửa sổ cam đó ở khung **1B**. Ta chia nó thành lưới **`4×4` ô nhỏ** (*cell*), mỗi ô `8×8` pixel. Trong mỗi ô, thuật toán tính đạo hàm gradient để xem các nét vẽ ở đó đang nghiêng hướng nào, rồi **chia đều góc `0°–180°` thành 9 ngăn hướng** (`0°, 20°, 40°, …, 160°`). Như ở ô cổ hươu này, nét nghiêng khoảng 60°–80° nên hai cột cam `60°` và `80°` ở biểu đồ **1C** vọt lên cao nhất.

Tiếp đó, để kết quả bớt nhạy với việc nét đậm hay nhạt, ta gom `2×2` ô liền kề thành **1 khối** (*block*) và chuẩn hóa độ dài khối đó. Trượt khối `2×2` bước 1 ô trong lưới `4×4`, ta có **`3 × 3 = 9` khối** chồng lấn nhau.

Cuối cùng ở khung **1C**, mình ghép hết lại: **9 khối × 4 ô/khối × 9 hướng = 324 chiều**.

Vậy **hết Bước 1**, từ 1 bức ảnh `256×256`, ta thu được một tập gồm **$M$ vector 324 chiều** (ảnh nhiều nét thì $M$ lớn, ảnh ít nét thì $M$ nhỏ), mỗi vector kèm theo tọa độ `(x, y)`.

---

### Slide 15 · Bước 2 · Túi từ thị giác (BoVW): gom về 1000 “từ thị giác” (~1 phút 40 giây)
Đến đây có một vấn đề: ảnh con hươu vẽ kỹ có thể ra 250 cửa sổ, còn ảnh vẽ thoáng chỉ ra 120 cửa sổ. Hai ảnh có số vector $M$ khác nhau thì chưa thể tính cosine được. Bước 2 — **Túi từ thị giác (Bag of Visual Words)** — sinh ra để ép mọi ảnh về đúng **một độ dài cố định**.

Ý tưởng của nó giống hệt như đọc văn bản bằng từ điển:
- *(Chỉ khung 2A)* **Học từ điển 1 lần:** Nhóm lấy mẫu khoảng **300.000** vector 324 chiều *chỉ từ 94 lớp train*, rồi chạy **`MiniBatchKMeans` với $K = 1000$ cụm**. Mỗi tâm cụm giờ đóng vai trò như một **“từ thị giác”** đại diện cho một kiểu nét hay gặp — ví dụ `#12` là nét dọc, `#87` là nét chéo giống cổ hươu, `#204` là vòng cong, `#519` là góc chân, `#891` là đốm nhỏ. Và nhấn mạnh lại là val với test không hề tham gia bước này.
- *(Chỉ khung 2B)* **Gán từ và đếm tần suất (TF):** Bây giờ có một ảnh mới đi vào. Mình lấy từng mảnh `32×32` của con hươu đem so xem nó gần tâm cụm nào nhất: mảnh cổ rơi vào `#87`, đốm cổ rơi vào `#891`, góc chân rơi vào `#519`. Sau đó mình **đếm xem mỗi từ xuất hiện bao nhiêu lần** (chính là **TF** — *Term Frequency*), tạo thành một bảng đếm **histogram đúng 1000 cột**. Ảnh vẽ kỹ hay vẽ thưa giờ đều ra đúng **1000 con số**.
- *(Chỉ khung 2C)* **Đánh trọng số TF-IDF:** Nhưng đếm thô thì không công bằng, vì những nét phổ biến như đoạn thẳng ngang hay dọc gần như ảnh nào cũng có rất nhiều. Nhóm nhân tần suất TF với trọng số **Smooth IDF**: $\mathrm{idf}(w) = \ln\!\left(\frac{N+1}{\mathrm{DF}(w)+1}\right) + 1$ (trong đó $\mathrm{DF}(w)$ là số ảnh có chứa từ $w$, còn cộng 1 ở trong để không chia cho 0 và cộng 1 ở ngoài để không có từ nào bị nhân thành 0). Kết quả là nét hiếm, mang tính nhận diện cao như đốm cổ hay góc sừng được **nhân trọng số lớn hơn**, còn nét quá phổ biến bị hạ xuống.

Vậy hết Bước 2, ta đã biết **ảnh này có những kiểu nét gì và nhiều cỡ nào**, nhưng vẫn thiếu một thông tin rất quan trọng: **nét đó nằm ở góc nào của bức ảnh?**

---

### Slide 16 · Bước 3 · Spatial Pyramid: thêm vị trí thành 5000-D và tính Cosine (~1 phút 35 giây)
Nếu bỏ qua vị trí, thì một hình có nét chéo ở góc trên phải (cổ hươu) và một hình có nét chéo ở góc dưới trái đều cho histogram giống hệt nhau. Bước 3 khôi phục lại bố cục không gian bằng **Spatial Pyramid Matching (SPM)** — tận dụng đúng tọa độ tâm `(x, y)` đã cất kỹ từ Bước 1.

*(Chỉ khung 3A)*  
Mình đếm bảng TF-IDF 1000 chiều ở **2 mức độ**:
- **Mức 1 (`1×1`):** đếm gộp trên **toàn bộ bức ảnh** → được 1 histogram 1000 chiều, nắm bắt tổng thể.
- **Mức 2 (`2×2`):** chia ảnh làm **4 góc phần tư** (`TL`, `TR`, `BL`, `BR`). Lúc này nhìn vào hình con hươu: phần đầu và cổ dài dồn vào góc trên phải `TR`, phần bụng và chân dồn xuống `BL` và `BR`, còn góc trên trái `TL` gần như trống. Mỗi góc cho ra 1 histogram 1000 chiều riêng.

*(Chỉ khung 3B)*  
Mình **nối tiếp cả 5 histogram** này lại với nhau (`1000 + 4 × 1000 = 5000`) → thu được **1 vector duy nhất 5000 chiều**!

Trước khi so sánh, nhóm làm thêm 2 bước chuẩn hóa nhỏ nhưng cực kỳ quan trọng:
1. **Nén căn bậc hai có dấu** ($\mathrm{sign}(v)\sqrt{|v|}$): để nếu có 1 từ lặp lại quá dày đặc (ví dụ hàng chục đốm trên thân vật) thì nó không "nuốt chửng" tín hiệu của các từ quan trọng khác.
2. **Chuẩn hóa L2** ($v / \|v\|_2$): đưa độ dài vector về đúng bằng 1.

*(Chỉ khung 3C)*  
Và đến đây thì vòng tròn khép lại đúng như công thức ở Slide 4: vì cả hình vẽ truy vấn lẫn toàn bộ 10.453 ảnh thật trong kho đều đã là vector đơn vị 5000 chiều, **độ tương đồng cosine chỉ còn là phép tích vô hướng $\hat{v}_s^{\top}\hat{v}_p$**. Kho ảnh được tính sẵn lưu thành ma trận; lúc người dùng truy vấn, hệ thống nhân ma trận một phát, xếp điểm từ cao xuống thấp, rồi trả về **Top-K ảnh** giống nhất.

*(Ngắt nhẹ 1 nhịp, chuyển sang Quốc Anh)*  
Tóm lại, toàn bộ hành trình của E1 là: `Ảnh 256×256` → `M × 324-D` (Dense HOG) → `1000 từ` (BoVW + TF-IDF) → `5 × 1000 = 5000-D` (SPM + căn bậc hai + L2) → **Cosine → Top-K**. Mọi kỹ thuật xử lý ảnh cổ điển đều đã được dùng hết mức, nhưng thực tế khi đối mặt với nét vẽ trừu tượng và nền ảnh phức tạp, nó vẫn còn giới hạn rất lớn.

Phần tiếp theo, em xin nhường lại cho bạn **Quốc Anh** trình bày phương pháp hiện đại dùng CLIP và kết quả thực nghiệm của nhóm ạ.

---

## Bộ câu hỏi phản biện & trả lời mẫu (Q&A)

### Nhóm 1 · Bài toán, dữ liệu & độ đo

**Q1. Vì sao nhóm chọn độ đo chính là `mAP@200` mà không chỉ dùng `mAP` toàn kho hoặc `P@10`?**
- **Trả lời:** `P@10` chỉ nhìn 10 ảnh đầu nên không phản ánh chất lượng xếp hạng sâu hơn. `mAP` toàn kho lại có mẫu số rất lớn khi mỗi lớp trong Sketchy có ~500 ảnh. `mAP@200` là chuẩn được đa số bài báo Zero-Shot SBIR trên Sketchy Extended dùng (gồm cả Sain et al., CVPR 2023), nên nhóm chọn làm độ đo chính để so sánh trực tiếp. Nhóm vẫn báo cáo đầy đủ `P@10`, `P@200`, `mAP` toàn kho và `MRR`.

**Q2. Công thức `mAP@200` chia cho `min(R, 200)` khác gì so với chia cho số ảnh đúng tìm được trong top-200?**
- **Trả lời:** Khác nhiều ạ. Nếu chia cho số ảnh đúng tìm được trong top-200, một truy vấn chỉ tìm được đúng 1 ảnh ở hạng 1 cũng được AP = 1, dễ gây ảo giác điểm cao. Còn khi chia cho $\min(R, 200)$, truy vấn chỉ đạt 1 khi **thực sự** đẩy toàn bộ $\min(R, 200)$ ảnh đúng lên đầu danh sách. Trong phụ lục nhóm vẫn báo cáo thêm cách chia kia để đối chiếu với paper gốc.

**Q3. Thế nào là chia zero-shot? Nếu chia ngẫu nhiên theo ảnh thì sao?**
- **Trả lời:** Nếu chia ngẫu nhiên theo ảnh, mô hình đã thấy cùng một lớp (thậm chí cùng vật thể) ở cả train lẫn test nên điểm cao giả tạo. Chia zero-shot là chia **theo lớp**: 94 lớp train, 10 lớp val, 21 lớp test hoàn toàn không giao nhau (0% trùng lớp và 0% trùng cặp ảnh – sketch). Mô hình buộc phải nhận ra lớp chưa từng học.

**Q4. Flickr15K có dùng để huấn luyện hay chọn siêu tham số không?**
- **Trả lời:** Không ạ. Flickr15K (33 lớp, 14.660 ảnh có 159 ảnh nhiễu, 330 sketch) được giữ độc lập hoàn toàn để kiểm tra khả năng tổng quát hóa sang một miền dữ liệu khác.

---

### Nhóm 2 · Tiền xử lý ảnh truyền thống (E1)

**Q5. Vì sao nhánh ảnh thật dùng lọc song phương (Bilateral Filter) mà không dùng lọc Gaussian thường?**
- **Trả lời:** Gaussian chỉ xét khoảng cách không gian nên làm mờ cả nhiễu lẫn **biên vật thể**, khiến Canny bị đứt hoặc mất cạnh. Lọc song phương (`d=9, sigmaColor=75, sigmaSpace=75`) thêm trọng số **chênh lệch cường độ sáng**: pixel cùng vùng nền/vân (gần màu nhau) được làm mịn mạnh, còn qua ranh giới vật thể (chênh sáng mạnh) thì giữ nguyên biên sắc nét cho Canny.

**Q6. Auto Canny tính ngưỡng như thế nào? Vì sao không cố định ngưỡng (ví dụ 100, 200)?**
- **Trả lời:** Ảnh thật có độ sáng, tương phản rất khác nhau. Ngưỡng cố định làm ảnh tối mất sạch biên còn ảnh sáng bị rối biên. Auto Canny lấy trung vị mức xám $v = \mathrm{median}(I)$, tự đặt ngưỡng dưới `max(0, (1 - 0,33)·v)` và ngưỡng trên `min(255, (1 + 0,33)·v)`, thích ứng riêng cho từng ảnh.

**Q7. Vì sao phải lọc thành phần liên thông (`min_area = 20`) và cắt sát khung bao (pad `10%`)?**
- **Trả lời:** Sau Canny vẫn còn nhiều đốm nhiễu/nét cỏ li ti rời rạc; `connectedComponentsWithStats` xóa mọi mảnh nhỏ hơn `20` pixel. Còn cắt sát khung bao (chừa viền 10%) và resize về `256×256` chuẩn hóa **tỉ lệ và vị trí vật thể**, giúp Spatial Pyramid so khớp được dù người dùng vẽ nhỏ ở góc hay vẽ đầy khung.

**Q8. Vì sao nhánh hình vẽ phải làm mảnh Zhang–Suen rồi lại giãn nét `3×3`?**
- **Trả lời:** Nét vẽ tay của mỗi người có độ dày rất khác nhau; nếu giãn thẳng nét dày sẽ càng phình to. Zhang–Suen chuẩn hóa mọi nét về đúng **1 pixel**, sau đó mới giãn `3×3` giống hệt nhánh ảnh thật — giúp hai bên cùng độ dày nét và chịu được sai lệch vị trí nhỏ (`±1` pixel) khi tính HOG.

---

### Nhóm 3 · Dense HOG, BoVW, TF-IDF, SPM & Đánh giá E1

**Q9. Vì sao dùng Dense HOG (quét lưới đều) thay vì keypoint SIFT/ORB?**
- **Trả lời:** SIFT/ORB cần góc/blob có kết cấu mạnh. Hình vẽ tay rất thưa, nhiều đường cong trơn và mảng trắng lớn nên bộ dò keypoint bắt được rất ít điểm hoặc rơi sai chỗ. Quét đều `32×32` bước `8` pixel đảm bảo mọi đoạn nét đều được mô tả.

**Q10. Con số 324 chiều của Dense HOG ở đâu ra?**
- **Trả lời:** Cửa sổ `32×32`, ô (*cell*) `8×8` → `4×4` ô. Mỗi ô tính histogram `9` hướng (`0°–180°`). Khối (*block*) `2×2` ô trượt bước `1` ô trong lưới `4×4` → `3×3 = 9` khối chồng lấn. Tổng: `9 × 4 × 9 = 324` chiều.

**Q11. Tại sao bỏ các cửa sổ dưới `2%` điểm nét?**
- **Trả lời:** `2%` của `32×32` (1024 px) là khoảng `20` pixel nét. Dưới mức đó gần như là nền trắng hoặc nhiễu vụn; bỏ đi giúp k-means sạch hơn, giảm nhiễu và tiết kiệm tính toán.

**Q12. Vì sao chọn `K = 1000` cho k-means?**
- **Trả lời:** `K` quá nhỏ (vd 100) khiến các nét khác nhau bị gộp chung, mất độ phân biệt. `K` quá lớn (vd 10.000) làm vector rất thưa (hai nét tay hơi lệch đã khác từ) và sau SPM thành `50.000` chiều gây nặng bộ nhớ. `K = 1000` (`5000-D` sau SPM) là điểm cân bằng phổ biến cho SBIR truyền thống.

**Q13. Vì sao công thức Smooth IDF cộng 1 ở cả trong và ngoài logarit?**
- **Trả lời:** Cộng 1 trong phân số $\frac{N+1}{\mathrm{DF}(w)+1}$ tránh chia cho 0 và làm log mượt hơn. Cộng 1 bên ngoài đảm bảo trọng số IDF luôn $\ge 1$, không có từ nào bị triệt tiêu hoàn toàn về 0.

**Q14. Vì sao lấy căn bậc hai có dấu (`sign(v)·√|v|`) trước khi chuẩn hóa L2?**
- **Trả lời:** Để nén biên độ (tương tự Hellinger kernel): tránh trường hợp 1–2 từ lặp lại quá nhiều lần (vd đoạn thẳng hoặc đốm lông) lấn át hoàn toàn các từ hiếm khác khi tính tích vô hướng cosine.

**Q15. Vì sao Spatial Pyramid chỉ dùng `1×1 + 2×2` (5 vùng) mà không thêm `4×4` (21 vùng)?**
- **Trả lời:** Nét vẽ tay hay xê dịch vị trí khá mạnh. Chia quá mịn `4×4` sẽ phạt nặng các hình giống nhau nhưng vẽ hơi lệch góc, đồng thời đẩy số chiều lên gấp hơn 4 lần (`21.000` chiều). Mức `1×1 + 2×2` giữ được bố cục tổng thể mà vẫn chịu được xê dịch.

**Q16. Tại sao E1 chỉ đạt `mAP@200 = 0,054` (nhưng `P@10 = 0,236`), và vì sao nhóm vẫn giữ làm kỹ?**
- **Trả lời:** E1 vẫn tìm được trung bình ~2–3 ảnh đúng trong 10 ảnh đầu (`P@10 = 0,236`), nhưng tụt sâu ở `mAP@200 = 0,054` vì 3 điểm yếu bản chất của đặc trưng thủ công: (1) biên nền trong ảnh thật quá rối, (2) biến mất thông tin màu sắc/ngữ nghĩa khi chỉ còn nét biên, và (3) không xử lý được nét vẽ trừu tượng giữa các người vẽ khác nhau. Giữ E1 làm mốc định lượng chặt chẽ vừa đáp ứng đúng yêu cầu môn xử lý ảnh CS406, vừa chứng minh rõ ràng vì sao cần sang mô hình học sâu có ngữ nghĩa như CLIP.

**Q17. Về mặt chi phí tính toán, E1 chạy nhanh hay chậm?**
- **Trả lời:** Phần tốn thời gian là tiền xử lý ảnh (Bilateral + Canny + Zhang–Suen) và trích Dense HOG khi tạo đặc trưng ban đầu cho toàn bộ kho 10.453 ảnh (~7 phút trên CPU). Nhưng bước này chỉ làm **1 lần** và lưu sẵn thành ma trận `5000-D`; khi truy vấn thực tế chỉ cần trích 1 ảnh sketch rồi nhân ma trận cosine nên vẫn rất nhanh.
