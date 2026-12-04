import torch
from tiny_mobilefacenet import TinyMobileFaceNet32

# 1. Nạp trọng số đã huấn luyện và gập sạch BatchNorm (đúng cấu trúc chạy trên mạch)
model = TinyMobileFaceNet32(embedding_size=128, use_bn=True)
model.load_state_dict(torch.load("weights/tiny_mobilefacenet_lfw.pt", map_location="cpu"))
folded = model.fold_bn().eval()

# 2. Tạo ảnh giả đúng kích thước đầu vào [Batch=1, Channels=3, Height=32, Width=32]
dummy_input = torch.randn(1, 3, 32, 32)

# 3. Trích xuất đồ thị tĩnh bằng TorchScript (không cần cài thêm thư viện!)
traced = torch.jit.trace(folded, dummy_input)
traced.save("tiny_mobilefacenet_graph.pt")
print("[OK] Đã xuất đồ thị tính toán tại: tiny_mobilefacenet_graph.pt")