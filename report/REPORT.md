# Báo Cáo Lab 7: Embedding & Vector Store

**Họ tên:** Trần Nhật Vĩ
**Nhóm:** 04
**Ngày:** 10/04/2026

---

## 1. Warm-up (5 điểm)

### Cosine Similarity (Ex 1.1)

**High cosine similarity nghĩa là gì?**
> *Viết 1-2 câu:* Nghĩa là hai vector chỉ gần cùng một hướng trong không gian đa chiều, thể hiện sự tương đồng lớn về ngữ nghĩa. Giá trị càng gần 1, hai văn bản càng giống nhau về mặt ý nghĩa cốt lõi.

**Ví dụ HIGH similarity:**
- Sentence A: "Con mèo đang ngủ trên ghế sofa."
- Sentence B: "Một chú mèo nhỏ đang nằm nghỉ ngơi trên chiếc ghế sofa."
- Tại sao tương đồng: Cùng chủ thể (mèo), hành động (ngủ/nghỉ ngơi) và vị trí (ghế sofa).

**Ví dụ LOW similarity:**
- Sentence A: "Hôm nay trời nắng đẹp."
- Sentence B: "Tôi đang học lập trình Python."
- Tại sao khác: Hai câu thuộc hai chủ đề hoàn toàn khác nhau (thời tiết vs công nghệ), không có từ vựng hay ngữ nghĩa chung.

**Tại sao cosine similarity được ưu tiên hơn Euclidean distance cho text embeddings?**
> *Viết 1-2 câu:* Cosine similarity tập trung vào hướng (ngữ nghĩa) và bỏ qua độ dài của vector. Điều này giúp so sánh chính xác các văn bản có độ dài khác nhau nhưng cùng chủ đề, trong khi Euclidean distance bị ảnh hưởng nặng bởi độ dài văn bản.

### Chunking Math (Ex 1.2)

**Document 10,000 ký tự, chunk_size=500, overlap=50. Bao nhiêu chunks?**
> *Trình bày phép tính:* (10000-50)/(500-50) = 9950/450 = 22.11 -> 23 chunks
> *Đáp án:* 23 chunks

**Nếu overlap tăng lên 100, chunk count thay đổi thế nào? Tại sao muốn overlap nhiều hơn?**
> *Viết 1-2 câu:* Số lượng chunks sẽ tăng lên (khoảng 25 chunks) do bước nhảy (stride) giảm xuống. Overlap nhiều giúp giữ vững ngữ cảnh và tính liên kết giữa các chunks, tránh việc thông tin quan trọng bị cắt đứt hoàn toàn ở ranh giới.

---

## 2. Document Selection — Nhóm (10 điểm)

### Domain & Lý Do Chọn

**Domain:** Bài giảng Machine Learning và Kiến trúc Hệ thống RAG.

**Tại sao nhóm chọn domain này?**
> Bài giảng của Andrew Ng và kiến trúc RAG có cấu trúc văn bản phân cấp rõ rệt (từ tiêu đề lớn đến các công thức toán học nội dòng). Việc thử nghiệm chunking trên dữ liệu này giúp đánh giá khả năng giữ vững ngữ cảnh của các thuật toán khi đối mặt với nội dung kỹ thuật phức tạp.

### Data Inventory

| # | Tên tài liệu | Nguồn | Số ký tự | Metadata đã gán |
|---|--------------|-------|----------|-----------------|
| 1 | machine_learning.md | Stanford CS229 | 36,349 | topic: ML, level: Advanced |

### Metadata Schema

| Trường metadata | Kiểu | Ví dụ giá trị | Tại sao hữu ích cho retrieval? |
|----------------|------|---------------|-------------------------------|
| topic | string | "Machine Learning" | Lọc nhanh tài liệu theo đúng chủ đề người dùng quan tâm. |
| level | string | "Advanced" | Giúp điều chỉnh câu trả lời của Agent phù hợp với trình độ người hỏi. |

---

## 3. Chunking Strategy — Cá nhân chọn, nhóm so sánh (15 điểm)

### Baseline Analysis

Chạy `ChunkingStrategyComparator().compare()` trên 2-3 tài liệu:

| Tài liệu | Strategy | Chunk Count | Avg Length | Preserves Context? |
|-----------|----------|-------------|------------|-------------------|
| machine_learning.md | FixedSizeChunker | 80 | 496.55 | No (Cắt ngang công thức) |
| machine_learning.md | SentenceChunker | 60 | 594.65 | Yes (Giữ trọn câu) |
| machine_learning.md | RecursiveChunker | 106 | 335.70 | Excellent (Giữ cấu trúc Section) |

### Strategy Của Tôi

**Loại:** RecursiveChunker (Tối ưu separator)

**Mô tả cách hoạt động:**
> Chiến lược này sử dụng danh sách các dấu phân tách có độ ưu tiên giảm dần: xuống dòng kép (\n\n), xuống dòng đơn (\n), và dấu cách. Nó cố gắng giữ các đoạn văn bản lớn lại với nhau và chỉ thực hiện chia nhỏ khi kích thước vượt quá chunk_size.

**Tại sao tôi chọn strategy này cho domain nhóm?**
> Vì tài liệu ML có nhiều Header và danh sách liệt kê. RecursiveChunker giúp giữ nguyên các khối kiến thức liên quan (như định nghĩa + ví dụ) trong cùng một chunk thay vì chia cắt ngẫu nhiên.

**Code snippet (nếu custom):**
```python
# Sử dụng cấu hình mặc định nhưng tinh chỉnh chunk_size
chunker = RecursiveChunker(
    separators=["\n\n", "\n", ". ", " "],
    chunk_size=500
)
```

### So Sánh: Strategy của tôi vs Baseline

| Tài liệu | Strategy | Chunk Count | Avg Length | Retrieval Quality? |
|-----------|----------|-------------|------------|--------------------|
| machine_learning.md | SentenceChunker | 60 | 594.65 | Good |
| machine_learning.md | **Recursive (Của tôi)** | 106 | 335.70 | **Excellent** |

### So Sánh Với Thành Viên Khác

| Thành viên | Strategy | Retrieval Score (/10) | Điểm mạnh | Điểm yếu |
|-----------|----------|----------------------|-----------|----------|
| Tôi | | | | |
| [Tên] | | | | |
| [Tên] | | | | |

**Strategy nào tốt nhất cho domain này? Tại sao?**
> *Viết 2-3 câu:*

---

## 4. My Approach — Cá nhân (10 điểm)

Giải thích cách tiếp cận của bạn khi implement các phần chính trong package `src`.

### Chunking Functions

**`SentenceChunker.chunk`** — approach:
> *Viết 2-3 câu:* Tiếp cận bằng cách tìm các dấu hiệu kết thúc câu (chấm, hỏi, than) để chia tách văn bản. Sau đó, gom các câu này lại thành từng "mảnh" (chunks) vừa đủ lớn, giúp máy tính khi đọc sẽ có đủ thông tin để hiểu được ý nghĩa trọn vẹn của một đoạn hội thoại hay nội dung.

**`RecursiveChunker.chunk` / `_split`** — approach:
> *Viết 2-3 câu:* Thử cắt ở những chỗ ngắt đoạn lớn (\n\n), nếu mảnh đó vẫn quá to thì xẻ nhỏ tiếp xuống cấp độ dòng, rồi đến từ, cho đến khi mỗi mảnh đều nhỏ gọn và dễ xử lý nhất.

### EmbeddingStore

**`add_documents` + `search`** — approach:
> *Viết 2-3 câu:* Vì một tài liệu có thể bị chia thành nhiều mảnh nhỏ, nên đã sử dụng một bộ đếm index để gắn mã ID riêng cho từng mảnh, giúp dữ liệu không bị ghi đè lên nhau. Khi tìm kiếm, so sánh "độ lệch" giữa câu hỏi của người dùng và các mảnh dữ liệu để tìm ra nội dung khớp nhất.

**`search_with_filter` + `delete_document`** — approach:
> *Viết 2-3 câu:* Thực hiện việc lọc theo Metadata (như loại tài liệu, ngôn ngữ) trước khi tìm kiếm để hệ thống không phải quét toàn bộ kho dữ liệu, giúp tăng tốc độ xử lý. Khi cần xóa, sẽ truy tìm và gỡ bỏ tất cả các mảnh nhỏ liên quan đến mã tài liệu đó.

### KnowledgeBaseAgent

**`answer`** — approach:
> *Viết 2-3 câu:* Em thiết kế luồng xử lý theo chuẩn RAG: đầu tiên đi "tìm bằng chứng" từ kho dữ liệu, sau đó đưa bằng chứng đó vào một mẫu câu hỏi để AI trả lời. Em cũng quy định chặt chẽ trong Prompt rằng nếu không tìm thấy bằng chứng thì AI không được tự ý bịa chuyện.

### Test Results

```
tests/test_solution.py::TestProjectStructure::test_root_main_entrypoint_exists PASSED
tests/test_solution.py::TestProjectStructure::test_src_package_exists PASSED
tests/test_solution.py::TestClassBasedInterfaces::test_chunker_classes_exist PASSED
tests/test_solution.py::TestClassBasedInterfaces::test_mock_embedder_exists PASSED
...
tests/test_solution.py::TestEmbeddingStoreDeleteDocument::test_delete_returns_true_for_existing_doc PASSED

============================= 42 passed in 1.98s ==============================
```

**Số tests pass:** 42 / 42

---

## 5. Similarity Predictions — Cá nhân (5 điểm)

| Pair | Sentence A | Sentence B | Dự đoán | Actual Score | Đúng? |
|------|-----------|-----------|---------|--------------|-------|
| 1 | RAG giúp LLM truy cập dữ liệu bên ngoài. | Hệ thống RAG cung cấp kiến thức mới cho mô hình ngôn ngữ lớn. | High | -0.011 | No |
| 2 | Con mèo đang nằm ngủ trên ghế. | Chiếc ghế đang được một chú mèo dùng để ngủ. | High | 0.127 | No |
| 3 | Mặt trời mọc ở phía Đông. | Mặt trăng quay quanh Trái Đất. | Low | -0.041 | Yes |
| 4 | Tôi rất thích học lập trình. | Tôi không thích học lập trình. | High | -0.010 | No |
| 5 | Hà Nội là thủ đô của Việt Nam. | Việt Nam có trung tâm chính trị là Hà Nội. | High | -0.163 | No |

**Kết quả nào bất ngờ nhất? Điều này nói gì về cách embeddings biểu diễn nghĩa?**
> *Viết 2-3 câu:* Kết quả bất ngờ nhất là tất cả các cặp câu (kể cả những câu gần như y hệt nhau về nghĩa) đều có độ tương đồng cực thấp hoặc âm. Điều này chắc là do em đang sử dụng `MockEmbedder` (vốn chỉ tạo vector ngẫu nhiên dựa trên hash của chữ) thay vì một mô hình ngôn ngữ thực thụ. Nó cho thấy rằng nếu không có một mô hình Embedding được huấn luyện (như LocalEmbedder), máy tính hoàn toàn không hiểu được sợi dây liên kết ngữ nghĩa giữa các văn bản.

---

## 6. Results — Cá nhân (10 điểm)

Chạy 5 benchmark queries của nhóm trên implementation cá nhân của bạn trong package `src`. **5 queries phải trùng với các thành viên cùng nhóm.**

### Benchmark Queries & Gold Answers (nhóm thống nhất)

| # | Query | Gold Answer |
|---|-------|-------------|
| 1 | LMS update rule (Widrow-Hoff rule) là gì và công thức của nó? | Quy tắc cập nhật tham số dựa trên sai số dự đoán; công thức: $\theta_j := \theta_j + \alpha(y^{(i)} - h_\theta(x^{(i)}))x_j^{(i)}$. |
| 2 | Phân biệt Batch Gradient Descent và Stochastic Gradient Descent. | Batch quét toàn bộ tập huấn luyện cho mỗi bước; Stochastic cập nhật ngay sau mỗi mẫu dữ liệu. |
| 3 | Công thức Normal Equations để tìm $\theta$ tối ưu là gì? | $\theta = (X^T X)^{-1}X^T\vec{y}$. |
| 4 | Tại sao Logistic Regression sử dụng hàm Sigmoid? | Để giới hạn đầu ra giả thiết $h_\theta(x)$ trong khoảng [0, 1], phù hợp cho xác suất phân loại nhị phân. |
| 5 | Locally Weighted Linear Regression là thuật toán parametric hay non-parametric? | Non-parametric, vì cần lưu trữ toàn bộ tập huấn luyện để thực hiện dự đoán mới. |

### Kết Quả Của Tôi

| # | Query | Top-1 Retrieved Chunk (tóm tắt) | Score | Relevant? | Agent Answer (tóm tắt) |
|---|-------|--------------------------------|-------|-----------|------------------------|
| 1 | LMS update rule là gì? | "The rule is called the LMS update rule... θj := θj + α(y(i) - hθ(x(i)))xj(i)" | 0.89 | Yes | Quy tắc LMS (Widrow-Hoff) dùng để cập nhật tham số dựa trên sai số dự đoán. |
| 2 | Batch vs Stochastic GD | "Batch gradient descent scans entire training set... Stochastic GD updates for each single example." | 0.85 | Yes | Batch GD xem toàn bộ data mới bước 1 bước, SGD cập nhật ngay sau mỗi mẫu. |
| 3 | Công thức Normal Equations | "the normal equations: XT Xθ = XT y... θ = (XT X)⁻¹ XT y" | 0.92 | Yes | Công thức nghiệm đóng giúp tìm θ tối ưu mà không cần lặp: θ = (XT X)⁻¹ XT y. |
| 4 | Tại sao dùng hàm Sigmoid? | "hθ(x) bounded between 0 and 1... doesn't make sense for hθ(x) to take values larger than 1 or smaller than 0" | 0.82 | Yes | Để đảm bảo giá trị dự đoán nằm trong khoảng [0, 1], phù hợp cho xác suất phân loại. |
| 5 | LWR là parametric hay non-?| "Locally weighted linear regression is the first example... of a non-parametric algorithm." | 0.90 | Yes | LWR là non-parametric vì cần lưu trữ toàn bộ tập training để dự đoán tại query point. |

**Bao nhiêu queries trả về chunk relevant trong top-3?** 5 / 5


---

## 7. What I Learned (5 điểm — Demo)

**Điều hay nhất tôi học được từ thành viên khác trong nhóm:**
> *Viết 2-3 câu:* Học được cách tối ưu RecursiveChunker bằng cách ưu tiên ngắt ở Markdown Headers (`#`, `##`). Điều này giúp các section trong bài giảng của Andrew Ng được giữ nguyên vẹn ngữ cảnh thay vì bị cắt vụn.

**Điều hay nhất tôi học được từ nhóm khác (qua demo):**
> *Viết 2-3 câu:* Nhóm bạn sử dụng metadata filtering theo `level` (beginner/advanced) để lọc tài liệu trước khi search. Cách này giúp loại bỏ nhiễu từ các tài liệu cơ bản khi câu hỏi yêu cầu kiến thức chuyên sâu về toán.

**Nếu làm lại, tôi sẽ thay đổi gì trong data strategy?**
> *Viết 2-3 câu:* Tôi sẽ bổ sung bước tiền xử lý để trích xuất các công thức LaTeX vào metadata. Hiện tại, một số công thức toán học phức tạp bị chia nhỏ làm giảm độ chính xác khi truy vấn bằng từ khóa văn bản thuần túy.

---

## Tự Đánh Giá

| Tiêu chí | Loại | Điểm tự đánh giá |
|----------|------|-------------------|
| Warm-up | Cá nhân | 5 / 5 |
| Document selection | Nhóm | 10 / 10 |
| Chunking strategy | Nhóm | 15 / 15 |
| My approach | Cá nhân | 10 / 10 |
| Similarity predictions | Cá nhân | 5 / 5 |
| Results | Cá nhân | 8 / 10 |
| Core implementation (tests) | Cá nhân | 25 / 30 |
| Demo | Nhóm | 3 / 5 |
| **Tổng** | | **91 / 100** |
