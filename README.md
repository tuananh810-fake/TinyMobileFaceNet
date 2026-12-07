# TinyMobileFaceNet: Ultra-Lightweight Face Recognition Model

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.8+-3776AB?style=for-the-badge&logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/PyTorch-2.0+-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" />
  <img src="https://img.shields.io/badge/Weight%20INT8-212.8%20KB-success?style=for-the-badge" />
  <img src="https://img.shields.io/badge/Full%20INT8%20LFW-97.43%25-blue?style=for-the-badge" />
  <img src="https://img.shields.io/badge/ROC%20AUC-0.9963-purple?style=for-the-badge" />
  <img src="https://img.shields.io/badge/License-MIT-green?style=for-the-badge" />
</p>

Tác giả: **Nguyễn Sỹ Tuấn Anh** ([@tuananh810-fake](https://github.com/tuananh810-fake))

**TinyMobileFaceNet** là một mô hình mạng nơ-ron tích chập siêu nhẹ dành cho bài toán nhận diện và xác thực khuôn mặt (Face Verification). Mô hình được kế thừa và tinh gọn trực tiếp từ kiến trúc nổi tiếng **MobileFaceNet (2018)** nhằm tối ưu hóa triệt để cho các hệ thống nhúng và bộ tăng tốc phần cứng FPGA **AMD Spartan-7 (`XC7S25`)** (**Zero FPGA External DDR** — nạp trọng số từng tầng qua `Weight Buffer 32 KB` từ Host Raspberry Pi 5, **100% Integer-Only INT8**).

---

## 🌟 Đặc điểm kỹ thuật nổi bật (Phiên bản v4 Space-to-Depth)

- **Đầu vào Hybrid Space-to-Depth:** `112 × 112` $\xrightarrow{\text{INTER\_AREA}}$ `64 × 64 × 3` $\xrightarrow{\text{Space-to-Depth (2x)}}$ **`32 × 32 × 12`** (`12.00 KB`, đệm 0 thành `16` kênh = `16.00 KB` theo chuẩn bộ nhớ `HWC-8` 64-bit, nằm gọn trong Ping-Pong RAM `16 KB`/bank — **0 tốn thêm BRAM, 0 tốn thêm DSP48E1, giữ nguyên 100% kiến trúc RTL 17 lớp sau**).
- **Tổng số phép tính (MACs) & Hiệu năng RTL:** **6,422,528 MACs (`6.42 MMACs`)** — kiến trúc **`8 PE` song song theo kênh ra (`OC_PAR = 8`, hiệu suất sử dụng PE 100% trên mọi tầng) + `2 DSP` hậu xử lý Pipeline 4 tầng** = **`10/80 DSP48E1 (12.5%)`**, đạt **`100 MHz`** với độ trễ tính toán lõi **`10.17 ms` (`1,016,652` chu kỳ, ~`98.4 FPS` compute-only)** (`8.03 ms` MAC thuần).
- **Dung lượng phần cứng Full-INT8 (Zero-BN, nạp trọng số từng tầng):**
  - Trọng số `Conv2d` (`INT8`): **217,952 bytes (`212.84 KB`)** *(tầng lớn nhất `32.0 KB`)*
  - Hệ số `PReLU` (`Q0.7 INT8`, `>> 7`): **1,728 bytes (`1.69 KB`)**
  - Hằng số `Bias` (`INT32`): **2,528 giá trị (`9.88 KB`)**
  - Hệ số tái lượng tử hóa `M` (`INT32`, dịch cố định `>> 16`): **2,528 giá trị (`9.88 KB`)**
  - Tài nguyên BRAM nội chip `XC7S25`: `Ping-Pong RAM` (`2 × 16 KB = 8.0 RAMB36E1`) + `Weight Buffer` (`32 KB = 8.0 RAMB36E1`) + `Param Buffer` (`512×72b = 1.0 RAMB36E1`) + `Skip RAM` (`4 KB = 1.0 RAMB36E1`) = **`18.0/45 RAMB36E1 (40.0%)`**.
- **Phương pháp huấn luyện:** **RetinaFace 5-Point Alignment** $\to$ **BatchNorm + Zero-BN Folding** $\to$ **Knowledge Distillation (Cosine + Pairwise RKD)** $\to$ **Huấn luyện song song FP32 & QAT Full-INT8 đối xứng (`[-127, +127]`)**.

---

## 📊 Kết quả kiểm tra độ tin cậy trên chuẩn LFW (10-Fold, 6,000 cặp ảnh)

| Phiên bản mô hình | Kiểu số học | 10-Fold Accuracy | ROC AUC | EER (%) | Threshold |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Bản v1 (No-BN + Haar Cascade, `32×32×3`) | FP32 | 90.45% | 0.9603 | 10.12% | 0.272 |
| Bản v2 Folded-BN (RetinaFace + RKD, `32×32×3`) | FP32 | 96.68% ± 0.83% | 0.9945 | 3.22% | 0.243 |
| Bản v3 QAT Full-INT8 (`32×32×3`, Bit-True Golden) | Full-INT8 | 97.07% ± 0.78% | 0.9941 | 3.27% | 0.240 |
| **Bản v4 Space-to-Depth (`32×32×12`, FP32)** | **FP32** | **97.98% ± 0.63%** | **0.9970** | **2.27%** | **0.248** |
| **🏆 Bản v4 Space-to-Depth (`32×32×12`, Bit-True Golden)** | **Full-INT8** | **97.43% ± 0.45%** | **0.9963** | **2.70%** | **0.242** |

<p align="center">
  <img src="docs/report_s2d_int8_final.png" alt="Space-to-Depth Full-INT8 LFW Benchmark Report" width="92%"/>
</p>

## ⚙️ Bộ tham số phần cứng Full-INT8 & Mã nguồn RTL VHDL (Đã kiểm chứng Bit-Exact)
- **Phiên bản mới nhất v4 Space-to-Depth (`32×32×12`, `97.43%` Bit-True INT8):**
  - Bảng tiêu chí phần cứng v4: [Hardware_Baseline_Spec_S2D.md](s2d_training_workspace/hardware_export_s2d/Hardware_Baseline_Spec_S2D.md)
  - Trọng số huấn luyện tốt nhất: `s2d_training_workspace/weights_fp32/best_s2d_fp32.pt` & `s2d_training_workspace/weights_int8/best_s2d_qat_int8.pt`
  - Gói phần cứng `.mem` + `quant_params.json` + `golden_vectors/` + gói đóng gói `packed_8pe/` (`64-bit HWC-8` & `72-bit Param`): `s2d_training_workspace/hardware_export_s2d/`
  - Script đóng gói & kiểm chứng Bit-Exact Python cho 8 PE: [pack_hw_8pe_mem.py](pack_hw_8pe_mem.py)
  - Lịch sử huấn luyện song song 1,240 epochs: [s2d_training_workspace/history_s2d_fp32_int8.csv](s2d_training_workspace/history_s2d_fp32_int8.csv)
- **Mã nguồn RTL VHDL tổng hợp được (AMD Vivado & GHDL — 10 khối chức năng):**
  - `rtl/`: [tmfn_pkg.vhd](rtl/tmfn_pkg.vhd), [tmfn_bram_subsys.vhd](rtl/tmfn_bram_subsys.vhd), [tmfn_data_router.vhd](rtl/tmfn_data_router.vhd), [tmfn_pe_array_8dsp.vhd](rtl/tmfn_pe_array_8dsp.vhd), [tmfn_post_proc_2dsp.vhd](rtl/tmfn_post_proc_2dsp.vhd), [tmfn_agu_rom.vhd](rtl/tmfn_agu_rom.vhd), [tmfn_out_pack.vhd](rtl/tmfn_out_pack.vhd), [tmfn_controller.vhd](rtl/tmfn_controller.vhd), [tmfn_top.vhd](rtl/tmfn_top.vhd)
  - Ràng buộc timing `100 MHz` cho Spartan-7: [constraints/xc7s25_100mhz.xdc](constraints/xc7s25_100mhz.xdc)
  - Testbench tự kiểm tra toàn mạng 18 tầng: [tb/tb_tmfn_full.vhd](tb/tb_tmfn_full.vhd) — **đã chạy mô phỏng thành công trên GHDL: khớp `128/128` byte Embedding (`0` sai lệch, `1,016,617` chu kỳ tính toán lõi ≈ `10.17 ms` @ `100 MHz`)!**
- **Phiên bản cơ sở v3 (`32×32×3`, `97.07%` Bit-True INT8):** `hardware_export/` ([Hardware_Baseline_Spec.md](hardware_export/Hardware_Baseline_Spec.md), [quant_params.json](hardware_export/quant_params.json))
- **Đặc tả kiến trúc FSMD 16 trạng thái (8 PE + 2 Post-Proc, Pipeline 100 MHz) cho VHDL/FPGA:** [docs/FSMD_Architecture_Spec.md](docs/FSMD_Architecture_Spec.md)
- **Cẩm nang giải mã CNN & Computational Graph:** [docs/Cam_Nang_CNN_Va_Graph_TinyMobileFaceNet.md](docs/Cam_Nang_CNN_Va_Graph_TinyMobileFaceNet.md)

### Chạy đóng gói 8-PE & mô phỏng RTL Bit-Exact (GHDL)
```bash
# 1. Đóng gói dữ liệu sang chuẩn 64-bit HWC-8 / 72-bit Param và tự kiểm chứng 18 tầng bằng Python
python pack_hw_8pe_mem.py

# 2. Biên dịch & chạy mô phỏng toàn mạng 18 tầng trên GHDL (yêu cầu đường dẫn không dấu)
ghdl -a --std=93c rtl/tmfn_pkg.vhd rtl/tmfn_bram_subsys.vhd rtl/tmfn_data_router.vhd \
  rtl/tmfn_pe_array_8dsp.vhd rtl/tmfn_post_proc_2dsp.vhd rtl/tmfn_agu_rom.vhd \
  rtl/tmfn_out_pack.vhd rtl/tmfn_controller.vhd rtl/tmfn_top.vhd tb/tb_tmfn_full.vhd
ghdl -e --std=93c tb_tmfn_full
ghdl -r --std=93c tb_tmfn_full
```

---

## 🚀 Cài đặt & Hướng dẫn sử dụng

### 1. Cài đặt môi trường
Yêu cầu Python 3.8+ và các thư viện cơ bản:
```bash
git clone https://github.com/tuananh810-fake/TinyMobileFaceNet.git
cd TinyMobileFaceNet
pip install -r requirements.txt
```

### 2. Đánh giá độ tin cậy (Benchmark)
Chạy script kiểm thử tự động để đo độ chính xác, vẽ đường cong ROC và xuất báo cáo:
```bash
python evaluate_benchmark.py
```
*(Nếu chưa có bộ ảnh LFW đầy đủ, script sẽ tự động sinh dữ liệu mô phỏng để bạn có thể kiểm thử toàn bộ pipeline tính toán ngay lập tức).*

### 3. Đăng ký khuôn mặt mới bằng Webcam
Bạn có thể tự đăng ký khuôn mặt của mình để thử nghiệm nhận diện:
```bash
# Thu thập 25 ảnh từ webcam (Nhấn Space để chụp, Q để thoát)
python dataset_manager.py --collect --name MyName --count 25

# Tự động cắt mặt về ma trận 32x32
python dataset_manager.py --process

# Xuất vector đặc trưng vào cơ sở dữ liệu face_database.pt
python dataset_manager.py --export-db
```

### 4. Chạy ứng dụng nhận diện thời gian thực (Webcam Demo)
Khởi động camera để nhận diện khuôn mặt trực tiếp:
```bash
python camera_demo.py
```
- Khung **XANH LÁ**: Nhận diện đúng danh tính đã đăng ký.
- Khung **ĐỎ**: Người lạ (Unknown).

---

## ☁️ Huấn luyện trên Google Colab
Dự án đi kèm notebook **`TinyMobileFaceNet_LFW_Colab_Training.ipynb`** giúp bạn có thể tự động tải tập dữ liệu LFW, chưng cất tri thức từ MobileFaceNet sang TinyMobileFaceNet trên GPU miễn phí của Google Colab mà không cần cài đặt phức tạp.

---

## 📄 Báo cáo kỹ thuật & Sơ đồ RTL chi tiết
- **Báo cáo thiết kế hướng dẫn RTL 100 MHz (28 trang, 8 PE + 2 Post-Proc = 10 DSP48E1, Pipeline Cấp 1+2, PDF + LaTeX):**
  👉 [docs/latex_rtl_report_100mhz/Bao_Cao_Thiet_Ke_RTL_TinyMobileFaceNet_100MHz.pdf](docs/latex_rtl_report_100mhz/Bao_Cao_Thiet_Ke_RTL_TinyMobileFaceNet_100MHz.pdf)
- **Bộ 3 sơ đồ kiến trúc Editorial (Datapath · FSMD · FSM V2 @ 100 MHz, PNG/SVG/HTML):**
  👉 [Datapath V2](docs/editorial_diagrams/tmfn_datapath_v2_editorial.png) · [FSMD V2](docs/editorial_diagrams/tmfn_fsmd_v2_editorial.png) · [FSM V2 (16 trạng thái)](docs/editorial_diagrams/tmfn_fsm_v2_editorial.png)
- **Báo cáo nâng cấp Space-to-Depth & Full-INT8 cho FPGA Spartan-7 (7 trang, PDF + LaTeX):**
  👉 [docs/Bao_Cao_Cap_Nhat_TinyMobileFaceNet_S2D_INT8.pdf](docs/Bao_Cao_Cap_Nhat_TinyMobileFaceNet_S2D_INT8.pdf)
- **Báo cáo kiểm tra tính tin cậy bản cơ sở (PDF + LaTeX):**
  👉 [docs/Kiem_Tra_Tinh_Tin_Cay_TinyMobileFaceNet.pdf](docs/Kiem_Tra_Tinh_Tin_Cay_TinyMobileFaceNet.pdf)

---

## 📜 Giấy phép & Trích dẫn
- Dự án phát hành theo giấy phép **[MIT License](LICENSE)**.
- Kiến trúc được kế thừa và lấy cảm hứng từ công trình:
  > Sheng Chen, Yang Liu, Xiang Gao, Zhen Han. *"MobileFaceNets: Efficient CNNs for Accurate Real-Time Face Verification on Mobile Devices"*, Biometrics Council, IEEE, 2018.
