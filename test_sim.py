from src.chunking import compute_similarity
from src.embeddings import MockEmbedder # Hoặc LocalEmbedder nếu đã cài đặt

# 1. Khởi tạo bộ chuyển đổi (Embedder)
embedder = MockEmbedder()

# 2. Chuyển văn bản thành vector (list các số thực)
vec1 = embedder("RAG giúp LLM truy cập dữ liệu bên ngoài.")
vec12 = embedder("Hệ thống RAG cung cấp kiến thức mới cho mô hình ngôn ngữ lớn.")
vec2 = embedder("Con mèo đang nằm ngủ trên ghế.")
vec22 = embedder("Chiếc ghế đang được một chú mèo dùng để ngủ.")
vec3 = embedder("Mặt trời mọc ở phía Đông.")
vec32 = embedder("Mặt trăng quay quanh Trái Đất.")
vec4 = embedder("Tôi rất thích học lập trình.")
vec42 = embedder("Tôi không thích học lập trình.")
vec5 = embedder("Hà Nội là thủ đô của Việt Nam.")
vec52 = embedder("Việt Nam có trung tâm chính trị là Hà Nội.")


# 3. Truyền 2 vector vào hàm để tính toán
score1 = compute_similarity(vec1, vec12)
score2 = compute_similarity(vec2, vec22)
score3 = compute_similarity(vec3, vec32)
score4 = compute_similarity(vec4, vec42)
score5 = compute_similarity(vec5, vec52)

print(f"Độ tương đồng 1: {score1}")
print(f"Độ tương đồng 2: {score2}")
print(f"Độ tương đồng 3: {score3}")
print(f"Độ tương đồng 4: {score4}")
print(f"Độ tương đồng 5: {score5}")

# Print:
# Độ tương đồng 1: -0.01112984282546001
# Độ tương đồng 2: 0.12657599210721088
# Độ tương đồng 3: -0.041044273975713454
# Độ tương đồng 4: -0.010418521082041174
# Độ tương đồng 5: -0.16327387016028247