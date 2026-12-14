# LFW Dataset (Labeled Faces in the Wild)

Mô hình **TinyMobileFaceNet** được huấn luyện và đánh giá trên bộ dữ liệu chuẩn **LFW** (Labeled Faces in the Wild):

- **Nguồn dữ liệu chính thức:** Đại học Massachusetts Amherst (UMass)
- **Trang chủ:** [http://vis-www.cs.umass.edu/lfw/](http://vis-www.cs.umass.edu/lfw/)
- **Tải ảnh LFW trực tiếp:**
  - [lfw.tgz (173 MB)](http://vis-www.cs.umass.edu/lfw/lfw.tgz) hoặc [lfw-funneled.tgz (233 MB)](http://vis-www.cs.umass.edu/lfw/lfw-funneled.tgz)

---

## 📁 Cấu trúc thư mục sau khi tải và giải nén

Để chạy kiểm thử benchmark trên máy cục bộ, bạn hãy giải nén ảnh khuôn mặt LFW vào thư mục `dataset/` theo cấu trúc sau:

```text
dataset/
├── pairs.txt                  # 6,000 cặp kiểm thử chuẩn (đã có sẵn)
├── README.md                  # Hướng dẫn này
└── lfw/                       # Thư mục ảnh khuôn mặt tải về
    ├── George_W_Bush/
    │   ├── George_W_Bush_0001.jpg
    │   └── ...
    ├── Colin_Powell/
    │   ├── Colin_Powell_0001.jpg
    │   └── ...
    └── ...
```

---

## ⚙️ Tiền xử lý (Preprocessing)

Trong quá trình huấn luyện và đánh giá:
1. Mỗi khuôn mặt trong tập LFW được phát hiện và căn chỉnh 5 điểm (RetinaFace 5-Point Alignment) theo khung vuông `112 × 112`.
2. Chuẩn hóa ảnh theo phiên bản mô hình:
   - **Bản v4 Space-to-Depth (khuyến nghị cho FPGA):** Co về **`64 × 64 × 3`** (`cv2.INTER_AREA`), gập *Space-to-Depth* ($r = 2$, 0 phép nhân) thành **`32 × 32 × 12`**, lượng tử hóa `INT8` đối xứng `[-127, +127]` và đệm 0 lên `16` kênh (`16.384 B`) theo chuẩn `HWC-8` 64-bit.
   - **Bản cơ sở v1–v3:** Co về **`32 × 32 × 3`** (`cv2.INTER_AREA`) và chuẩn hóa $x_{\text{norm}} = (x - 127.5) / 128.0$.
3. Đưa vào mô hình `TinyMobileFaceNet` để trích xuất vector đặc trưng khuôn mặt **128 chiều (`[B, 128]`)**.
