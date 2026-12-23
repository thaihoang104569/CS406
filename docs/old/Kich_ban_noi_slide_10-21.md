# Kịch bản nói · Slide 10–21

Cách đọc: câu ngắn, nói ý nghĩa trước rồi mới tới con số. Chữ *nghiêng* trong ngoặc là gợi ý, không đọc thành tiếng.

---

## Slide 10 · Phương pháp 2: CLIP + Prompt Learning
**Thành viên B · ~1 phút 30 giây**

Phương pháp thứ hai dựa trên CLIP. Nhóm cài đặt lại hướng prompt learning cho CLIP của Sain và cộng sự, CVPR 2023, và áp dụng vào bài toán của nhóm.

Trước hết, vì sao chọn CLIP. CLIP đã học từ hàng trăm triệu cặp ảnh và câu mô tả, nên nó hiểu khá tốt "ảnh này là gì". Vấn đề là CLIP gần như chỉ thấy ảnh chụp, rất ít thấy hình vẽ tay. Vì vậy, nếu đưa thẳng một sketch vào CLIP, kết quả chưa tốt.

Cách đơn giản là huấn luyện lại toàn bộ CLIP trên sketch. Nhưng làm vậy mô hình dễ quên những gì đã học, và mất luôn khả năng nhận ra các lớp mới. Nên nhóm làm ngược lại: **giữ nguyên CLIP, chỉ thêm vào một ít tham số nhỏ để "chỉ đường" cho nó.**

Nhìn sơ đồ từ trái sang phải:
- Có hai nhánh, một nhánh cho sketch, một nhánh cho ảnh thật. Cả hai đều xuất phát từ cùng bộ mã hóa ảnh của CLIP.
- Mỗi nhánh được gắn thêm một **prompt**: vài vector học được, chèn vào đầu chuỗi đầu vào. Có thể hiểu prompt như một "lời dặn" cho CLIP: *"đây là hình vẽ tay, hãy nhìn theo kiểu hình vẽ"*. Nhánh sketch có prompt riêng, nhánh ảnh có prompt riêng.
- Toàn bộ CLIP bị khóa lại, chỉ có prompt và các lớp chuẩn hóa LayerNorm của mỗi nhánh được học. LayerNorm giúp chỉnh nhẹ thang đo đặc trưng cho từng miền mà không làm hỏng kiến thức cũ.
- Đầu ra mỗi nhánh là một vector 512 chiều. Sketch và ảnh nào cùng lớp thì hai vector phải gần nhau.

Ở phía dưới là bộ mã hóa văn bản của CLIP, cũng bị khóa. Nó biến câu "a photo of a" + tên lớp thành một vector, gọi là mỏ neo ngữ nghĩa của lớp đó. Mỏ neo này dùng trong hàm mục tiêu ở slide sau.

Điểm đáng chú ý: phần học được chỉ khoảng 85 nghìn tham số, trong khi CLIP có khoảng 150 triệu. Nhờ vậy nhóm huấn luyện được trên một GPU T4 miễn phí của Kaggle.

---

## Slide 11 · Hàm mục tiêu
**Thành viên B · ~1 phút 30 giây**

Mô hình học bằng hai mục tiêu, mỗi mục tiêu dạy một điều khác nhau.

**Thứ nhất, triplet loss: dạy mô hình ghép hình dạng.** Mỗi lần học, nhóm lấy một sketch, một ảnh cùng lớp và một ảnh khác lớp. Mô hình phải đặt sketch gần ảnh cùng lớp hơn ảnh khác lớp, và gần hơn ít nhất một khoảng lề. Ví dụ sketch con mèo phải gần ảnh con mèo hơn ảnh cái ghế. Nếu đã cách đủ xa thì loss bằng 0, không cần học thêm.

**Thứ hai, classification loss: dạy mô hình hiểu ngữ nghĩa.** Vector của sketch, và cả vector của ảnh, được so với mỏ neo văn bản của tất cả các lớp. Mô hình phải chọn đúng lớp. Nói cách khác, vector của sketch con mèo phải nằm gần chữ "mèo" trong không gian của CLIP. Hệ số τ điều chỉnh độ "gắt" của việc chọn lớp.

**Hàm tổng** là triplet loss cộng với λ lần classification loss, λ bằng 0,5.

Ý quan trọng nhất nằm ở khung bên phải: **vì sao mô hình nhận ra được lớp chưa từng thấy.** Classification loss buộc mọi vector bám vào không gian ngôn ngữ của CLIP. Không gian này đã có sẵn chỗ cho rất nhiều khái niệm, kể cả những lớp nhóm không dùng để huấn luyện, ví dụ hươu cao cổ. Nên khi gặp sketch hươu cao cổ, vector của nó vẫn rơi vào đúng vùng, gần ảnh hươu cao cổ.

Để kiểm chứng điều này, nhóm có hai thí nghiệm: E3 bỏ hẳn classification loss, E4 có đầy đủ. So hai kết quả sẽ biết classification loss thật sự giúp được bao nhiêu.

Lưu ý: classification loss chỉ dùng tên các lớp huấn luyện. Tên các lớp test không bao giờ xuất hiện khi học.

---

## Slide 12 · Huấn luyện và suy luận
**Thành viên B · ~1 phút**

Bảng này là cấu hình huấn luyện.

- Mô hình nền là CLIP ViT-B/32, ảnh đầu vào 224×224. Đây là bản CLIP nhỏ nhất, vừa với GPU T4.
- Mỗi nhánh có prompt gồm 3 vector, chèn ở tầng đầu.
- Ảnh huấn luyện được cắt ngẫu nhiên và lật ngang, để mô hình không học thuộc vị trí hay hướng của vật.
- Tối ưu bằng Adam, tốc độ học nhỏ 1e-5, vì chỉ cần chỉnh nhẹ. Batch 64, tối đa 60 epoch.
- **Điểm quan trọng: chọn epoch tốt nhất bằng tập validation riêng, không bao giờ dùng tập test.** Sau mỗi epoch, nhóm đo mAP@200 trên 10 lớp validation và giữ lại checkpoint tốt nhất.
- Dùng mixed precision để chạy nhanh hơn và tốn ít bộ nhớ hơn trên GPU.

Bên phải là cách dùng mô hình khi tìm kiếm. Toàn bộ ảnh trong kho được mã hóa **một lần** thành vector và lưu sẵn vào chỉ mục FAISS. Khi người dùng vẽ, chỉ cần chạy sketch qua nhánh sketch một lần, rồi tìm các vector ảnh gần nhất. Việc tìm chỉ mất vài mili-giây, nên dùng được thời gian thực.

---

## Slide 13 · Dữ liệu
**Thành viên A · ~1 phút**

Nhóm dùng hai bộ dữ liệu, mỗi bộ có một vai trò.

**Sketchy Extended là bộ chính**, dùng cho mọi thí nghiệm. Bộ này có 125 lớp, khoảng 73 nghìn ảnh thật và 75 nghìn sketch. Sketch được tạo bằng cách cho người xem ảnh trong vài giây rồi vẽ lại theo trí nhớ, nên mỗi ảnh gốc có khoảng 6 sketch. Đây là bộ chuẩn để so sánh trong các nghiên cứu SBIR.

**Flickr15K là bộ kiểm tra phụ.** Bộ này có 33 lớp, gần 15 nghìn ảnh và 330 sketch. Điều đặc biệt: các lớp được chia theo **hình dạng**, không theo tên vật. Ví dụ lớp "vật tròn" gồm cả mặt trăng, vòng quay London Eye và khinh khí cầu. Vì vậy bộ này kiểm tra xem mô hình có thật sự nhìn hình dạng hay không. Nhóm giữ lại 159 ảnh không có nhãn trong kho làm ảnh nhiễu, để việc tìm kiếm khó và giống thực tế hơn.

---

## Slide 14 · Phân chia zero-shot
**Thành viên A · ~1 phút 15 giây**

Đây là phần nhóm làm cẩn thận nhất. Mục tiêu là đo đúng khả năng của mô hình với **những lớp nó chưa từng thấy**.

Nhóm chia theo **lớp**, không chia theo ảnh, và chia **trước mọi bước xử lý**:
- 21 lớp được giữ riêng làm tập test. Đây là split chuẩn mà các nghiên cứu khác cũng dùng, nên kết quả so sánh được. 21 lớp này cũng không nằm trong ImageNet-1k, để mô hình nền không thể đã học chúng.
- 104 lớp còn lại chia tiếp: 94 lớp để huấn luyện, 10 lớp làm validation. 10 lớp validation đóng vai "lớp mới giả", dùng để chọn siêu tham số và epoch.

Ba nguyên tắc chống rò rỉ:
1. Không dùng lớp test cho bất kỳ quyết định nào: không chọn siêu tham số, không dừng sớm, không xây codebook.
2. Tên lớp test không xuất hiện trong lúc huấn luyện.
3. Có script kiểm tra tự động. Script đã chạy: không có lớp nào nằm ở hai tập, không có cặp sketch–ảnh nào bị tách ra hai tập.

Tập test chỉ được chạy **một lần** để lấy kết quả cuối. Nhờ vậy con số báo cáo phản ánh đúng khả năng thật, không bị thổi phồng.

---

## Slide 15 · Độ đo đánh giá
**Thành viên A · ~1 phút 15 giây**

Đây là bài toán tìm kiếm, nên nhóm dùng độ đo về **thứ hạng**: ảnh đúng có được xếp lên đầu hay không.

- **P@K**, độ chính xác tại K: trong K kết quả đầu, bao nhiêu phần trăm là ảnh đúng lớp. P@10 phản ánh trực tiếp trải nghiệm người dùng, vì người dùng thường chỉ xem trang đầu.
- **AP**, độ chính xác trung bình của một truy vấn: thưởng điểm cao khi ảnh đúng nằm càng sớm. Hai danh sách có cùng số ảnh đúng, nhưng danh sách nào đưa ảnh đúng lên trước sẽ có AP cao hơn.
- **mAP**: trung bình AP của mọi truy vấn, tức đánh giá cả hệ thống.
- **mAP@200 là độ đo chính**: chỉ xét 200 kết quả đầu, và chia cho số ảnh đúng tối đa có thể có trong 200 vị trí đó. Nhờ vậy một truy vấn hoàn hảo luôn đạt đúng 1, dù lớp đó có bao nhiêu ảnh.

Ngoài độ chính xác, nhóm còn đo **chi phí**: thời gian trích đặc trưng, thời gian một truy vấn và bộ nhớ của chỉ mục. Một hệ thống tìm kiếm tốt phải vừa đúng vừa nhanh.

---

## Slide 16 · Thiết kế thí nghiệm
**Thành viên B · ~1 phút 15 giây**

Nhóm có sáu thí nghiệm, mỗi thí nghiệm trả lời một câu hỏi.

- **E1, phương pháp truyền thống**: đặc trưng do con người thiết kế làm được tới đâu. Đây là mốc so sánh.
- **E2, CLIP giữ nguyên, chưa học gì thêm**: riêng kiến thức có sẵn của CLIP đã giải quyết được bao nhiêu.
- **E3, thêm prompt, chỉ học bằng triplet loss**: prompt giúp thêm bao nhiêu so với E2.
- **E4, phương pháp đầy đủ, thêm classification loss**: phần ngữ nghĩa giúp thêm bao nhiêu với lớp mới.
- **E5, chi phí**: tốc độ và bộ nhớ của từng phương pháp.
- **E6, sketch tự vẽ**: mô hình có dùng được với nét vẽ của người thật, ngoài bộ dữ liệu, hay không.

Điểm nhóm muốn nhấn mạnh: **E2, E3, E4 là một chuỗi, mỗi bước thêm đúng một thành phần.** Nhờ vậy, chênh lệch giữa hai bước liền nhau cho biết chính xác thành phần vừa thêm đóng góp bao nhiêu. Tất cả dùng chung tập test và chung một module đánh giá, nên so sánh công bằng.

---

## Slide 17 · Phân tích
**Thành viên B · ~1 phút 15 giây**

Ngoài con số, nhóm muốn hiểu **vì sao mô hình đúng và vì sao sai**.

- **Định tính**: hiển thị 10 kết quả đầu cho một số sketch tiêu biểu, đánh dấu đúng sai, chia ba nhóm: làm tốt, chưa tốt và sai hoàn toàn. Với phương pháp truyền thống, nhóm hiển thị thêm các bước trung gian như ảnh biên, để thấy phương pháp "nhìn" ảnh ra sao.
- **Phân tích lỗi**: tính điểm riêng cho từng lớp để biết lớp nào dễ, lớp nào khó; và lập bảng nhầm lẫn để tìm các cặp lớp hay bị lẫn với nhau. Dự đoán ban đầu là lỗi đến từ sketch quá đơn giản, ảnh nền rối, hoặc hai lớp có hình dạng giống nhau.
- **Trực quan không gian vector**: vẽ sketch và ảnh lên mặt phẳng hai chiều, trước và sau khi học prompt. Nếu phương pháp hiệu quả, sketch và ảnh cùng lớp sẽ gom lại thành từng cụm.
- **E6, sketch tự vẽ**: thu 40 đến 50 sketch, vẽ trên máy và vẽ trên giấy rồi chụp lại. Nhóm chỉ thu sau khi đã chốt mô hình, để không vô tình chỉnh mô hình theo chúng. Với ảnh chụp từ giấy, nhóm làm sạch trước: ước lượng và trừ nền để bỏ bóng, rồi ngưỡng hóa thích nghi để tách nét vẽ.

---

## Slide 18 · Triển khai và demo
**Thành viên A · ~1 phút**

Về công cụ: xử lý ảnh truyền thống dùng OpenCV, scikit-image và NumPy; k-means dùng scikit-learn; học sâu dùng PyTorch và open_clip; tìm kiếm vector dùng FAISS; demo dùng Gradio. Mã nguồn để trên GitHub, huấn luyện chạy trên GPU của Kaggle.

Demo có ý tưởng đơn giản: **vẽ là tìm.**
- Người dùng vẽ trực tiếp trên khung vẽ, hoặc tải lên ảnh chụp một hình vẽ trên giấy.
- Chọn phương pháp: truyền thống, CLIP giữ nguyên, hoặc CLIP + prompt.
- Hệ thống trả về các ảnh giống nhất, kèm điểm tương đồng và thời gian tìm.
- Với phương pháp truyền thống, demo hiện thêm hình sau tiền xử lý, để người xem thấy phương pháp này dựa vào đường biên ra sao.

Demo chạy bằng mô hình thật của nhóm, không phải giao diện mô phỏng. Cùng một hình vẽ, người xem có thể đổi qua lại giữa ba phương pháp để thấy khác biệt.

---

## Slide 19 · Kế hoạch
**Thành viên A · ~45 giây**

Nhóm làm trong bốn tuần, hai nhánh chạy song song: em phụ trách nhánh truyền thống và hạ tầng, bạn B phụ trách nhánh học sâu và phân tích.

- **Tuần 1**: dựng repo, chia dữ liệu, kiểm tra rò rỉ, khung mô hình, và chạy E2.
- **Tuần 2**: chạy phương pháp truyền thống E1, và huấn luyện E3, E4.
- **Tuần 3**: làm demo, đo chi phí, phân tích lỗi, thu sketch tự vẽ cho E6.
- **Tuần 4**: dành một phần làm vùng đệm cho việc bị trễ, rồi viết báo cáo, làm slide và quay video demo.

Để hai nhánh không phải chờ nhau, nhánh học sâu xuất sẵn dữ liệu vector của E2 từ tuần 1 để làm demo trước. Khi có mô hình tốt hơn, chỉ cần thay đường dẫn.

---

## Slide 20 · Rủi ro và phương án
**Thành viên B · ~1 phút**

Nhóm lường trước năm rủi ro:

1. **Rò rỉ dữ liệu**, làm kết quả đẹp giả tạo. Phương án: chia theo lớp ngay từ đầu, không dùng lớp test cho bất kỳ quyết định nào, và có script tự kiểm tra.
2. **Thiếu GPU.** Kaggle chỉ cho 30 giờ mỗi tuần và tối đa 12 giờ mỗi phiên. Phương án: dùng mô hình nhỏ ViT-B/32, mixed precision, chia việc cho hai tài khoản, lưu checkpoint mỗi epoch để chạy tiếp nếu bị ngắt.
3. **Kết quả thấp hơn kỳ vọng.** Phương án: kiểm tra lại từng thành phần, báo cáo trung thực và phân tích nguyên nhân. Một kết quả không cao nhưng được giải thích rõ vẫn có giá trị.
4. **Ảnh nền phức tạp làm đường biên nhiễu**, phương pháp truyền thống kém đi. Phương án: lọc làm mịn giữ cạnh, và bỏ các mảnh biên nhỏ lẻ.
5. **Dữ liệu lớn làm k-means chậm.** Phương án: phát triển trên tập con, dùng phiên bản k-means theo lô nhỏ, và lưu đặc trưng ra đĩa theo từng phần.

---

## Slide 21 · Kết thúc
**Thành viên B · ~30 giây, sau đó hỏi đáp**

Tóm lại, nhóm giải bài toán tìm ảnh bằng hình vẽ, trong tình huống khó là **các lớp cần tìm chưa từng xuất hiện khi huấn luyện**. Nhóm so sánh một phương pháp truyền thống với CLIP giữ nguyên và CLIP có prompt. Chuỗi thí nghiệm E2, E3, E4 cho biết từng thành phần đóng góp bao nhiêu, và E6 cùng demo kiểm tra mô hình với nét vẽ thật.

Cảm ơn thầy và các bạn đã lắng nghe. Nhóm rất mong nhận được câu hỏi và góp ý.

### Chuẩn bị câu hỏi (không đọc)
- **Phương pháp này nhóm tự nghĩ ra à?** → *Không. Nhóm cài đặt lại hướng prompt learning cho CLIP của Sain et al. (CVPR 2023), tự viết code. Phần của nhóm: cách chia val riêng để chọn epoch, chuỗi ablation E1–E4, phân tích lỗi, sketch tự vẽ và demo.*
- **Vì sao không huấn luyện lại toàn bộ CLIP?** → *Huấn luyện lại toàn bộ làm CLIP quên kiến thức cũ và mất khả năng nhận lớp mới. Chỉ học prompt và LayerNorm, khoảng 85 nghìn tham số, giữ được kiến thức đó.*
- **Vì sao prompt chỉ ở tầng đầu?** → *Chèn ở mọi tầng không cho kết quả tốt hơn mà tốn thêm tham số, nên nhóm chọn cách gọn hơn.*
- **Vì sao chia 104/21?** → *Đây là split chuẩn trong các nghiên cứu zero-shot trên Sketchy, 21 lớp test nằm ngoài ImageNet-1k, nên kết quả so sánh được với nghiên cứu khác.*
- **CLIP học từ dữ liệu web, vậy "chưa từng thấy" có thật không?** → *Đây là hạn chế nhóm thừa nhận. E2 đo đúng phần kiến thức có sẵn này, nên phần cải thiện từ E2 lên E3, E4 là do nhóm huấn luyện.*
- **Phương pháp truyền thống đóng góp gì?** → *Áp dụng trọn vẹn kỹ thuật xử lý ảnh của môn học, dễ giải thích, chạy trên CPU, và là mốc để đo mức cải thiện.*
- **τ = 0,01 lấy ở đâu?** → *Nhiệt độ này chưa được công bố cụ thể, nên nhóm lấy theo CLIP và sẽ chọn lại bằng tập validation.*
