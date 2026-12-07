# Bảng Tiêu Chí Gốc Phần Cứng — Phiên Bản v4 Space-to-Depth (`TinyMobileFaceNet-S2D`)

- **Mô hình:** `TinyMobileFaceNet-S2D` (v4 Hybrid `INTER_AREA 112→64` + `Space-to-Depth 2× → 32×32×12`, Full-INT8 QAT, 0 lớp BatchNorm)
- **Tác giả:** Nguyễn Sỹ Tuấn Anh
- **Phần cứng mục tiêu:** **AMD Spartan-7 `XC7S25CSGA225-1`** (`80 DSP48E1`, `45 RAMB36E1`, `F_clk = 100 MHz`)
- **Định dạng số học Bit-True:** `INT8 × INT8 → ACC INT32 + Bias INT32 → SymRoundShift(*M, 16) → PReLU Q0.7 (>>> 7) / Residual Add (>>> 15) → Clamp[-127, +127]`

---

## 1. Chỉ tiêu độ tin cậy chuẩn 10-Fold LFW (6.000 cặp ảnh)

| Phiên bản mô hình (`32×32×12` S2D) | 10-Fold Accuracy | ROC AUC | Equal Error Rate (EER) | Threshold |
| :--- | :---: | :---: | :---: | :---: |
| FP32 (Song song 1,240 epochs) | `97.98% ± 0.63%` | `0.9970` | `2.27%` | `0.248` |
| **Bit-True Full-INT8 (Integer-Only Golden Model)** | **`97.43% ± 0.45%`** | **`0.9963`** | **`2.70%`** | **`0.242`** |

---

## 2. Tổng hợp tài nguyên phần cứng chuẩn 8 PE (`OC_PAR = 8`, Pipeline Cấp 1+2 @ 100 MHz)

| Tiêu chí phần cứng | Giá trị chính xác | Ghi chú thiết kế RTL (`XC7S25`) |
| :--- | :---: | :--- |
| Tổng số tầng tích chập | **18 tầng `Conv2d`** | `1` Std 3×3 + `5` DW 3×3 + `11` PW 1×1 + `1` GDConv 4×4 (0 BN) |
| **Tổng số phép tính (MACs)** | **6,422,528 (`6.423 MMACs`)** | **`8 PE` MAC (`802,816` clk = `8.03 ms`) + `16×13,360` ctrl/post + `76` = `1,016,652` clk (`10.17 ms` lõi @ `100 MHz`)** |
| **Tài nguyên `DSP48E1`** | **`10 / 80` (`12.5%`)** | `8` (`PE_Array_8DSP`, 100% hiệu suất mọi tầng) + `2` (`Post_Proc_2DSP`) |
| **Tài nguyên `RAMB36E1`** | **`18.0 / 45` (`40.0%`)** | Ping-Pong `8.0` (`2×16 KB`) + Weight `8.0` (`32 KB`) + Param `1.0` (`512×72b`) + Skip `1.0` (`4 KB`) |
| Trọng số `Conv2d` (`weights_int8.mem`) | **217,952 B (`212.84 KB`)** | Nạp từng tầng vào `Weight Buffer 32 KB` (`max = 32,768 B` tại `L12, L13, L15, L16, L18`) |
| Hệ số `PReLU` (`prelu_q07.mem`) | **1,728 B (`1.69 KB`)** | `INT8` fixed-point `Q0.7` (`>>> 7`), gộp vào bit `[7:0]` của `Param Buffer 72-bit` |
| Hằng số `Bias` (`bias_int32.mem`) | **2,528 giá trị (`9.88 KB`)** | `INT32` (biên độ thực tế `[-63,971 .. +49,865]`), gộp vào `[71:40]` của `Param Buffer 72-bit` |
| Hệ số tái lượng tử `M` (`requant_mult_int32.mem`) | **2,528 giá trị (`9.88 KB`)** | `M ∈ [22 .. 2,914]` (`≤ 12-bit`), `SymRoundShift(acc×M, 16)`, gộp vào `[39:8]` |
| Hệ số Residual (`shift = 15`) | **Stage 2 (`L09`):** `m_skip=25491`, `m_branch=23713`<br>**Stage 4 (`L15`):** `m_skip=18689`, `m_branch=30109` | Bắt buộc `Clamp[-127,+127]` nhánh chính trước khi cộng với `Skip BRAM` |
| Đầu vào FPGA (`HWC-8` 64-bit) | **`32×32×12` (`12.00 KB`)** | Đệm 0 thành `16` kênh (`16.00 KB = 2,048 × 64-bit`) nằm gọn trong Bank A |

---

## 3. Bảng chi tiết 18 tầng (`s2d_training_workspace/hardware_export_s2d/quant_params.json`)

| # | Tên tầng | Input `(C,H,W)` | Output `(C,H,W)` | Kernel/S/G | PReLU | `mac_steps` (8 PE) | MACs | Weight (B) | Act Out (B) |
| :-: | :--- | :---: | :---: | :---: | :-: | :-: | ---: | ---: | ---: |
| 01 | `L01_stem` | `(12, 32, 32)` *(pad 16)* | `(32, 16, 16)` | `3×3/s2/g1` | Có | `108` | 884,736 | 3,456 | 8,192 |
| 02 | `L02_dw_stem_dw` | `(32, 16, 16)` | `(32, 16, 16)` | `3×3/s1/g32` | Có | `9` | 73,728 | 288 | 8,192 |
| 03 | `L03_dw_stem_pw` | `(32, 16, 16)` | `(32, 16, 16)` | `1×1/s1/g1` | Không | `32` | 262,144 | 1,024 | 8,192 |
| 04 | `L04_s1_exp` | `(32, 16, 16)` | `(64, 16, 16)` | `1×1/s1/g1` | Có | `32` | 524,288 | 2,048 | 16,384 |
| 05 | `L05_s1_dw` | `(64, 16, 16)` | `(64, 8, 8)` | `3×3/s2/g64` | Có | `9` | 36,864 | 576 | 4,096 |
| 06 | `L06_s1_pw` | `(64, 8, 8)` | `(64, 8, 8)` | `1×1/s1/g1` | Không | `64` | 262,144 | 4,096 | 4,096 *(Save Skip)* |
| 07 | `L07_s2_exp` | `(64, 8, 8)` | `(128, 8, 8)` | `1×1/s1/g1` | Có | `64` | 524,288 | 8,192 | 8,192 |
| 08 | `L08_s2_dw` | `(128, 8, 8)` | `(128, 8, 8)` | `3×3/s1/g128` | Có | `9` | 73,728 | 1,152 | 8,192 |
| 09 | `L09_s2_pw` | `(128, 8, 8)` | `(64, 8, 8)` | `1×1/s1/g1` | Không | `128` | 524,288 | 8,192 | 4,096 *(+Res2)* |
| 10 | `L10_s3_exp` | `(64, 8, 8)` | `(256, 8, 8)` | `1×1/s1/g1` | Có | `64` | 1,048,576 | 16,384 | 16,384 |
| 11 | `L11_s3_dw` | `(256, 8, 8)` | `(256, 4, 4)` | `3×3/s2/g256` | Có | `9` | 36,864 | 2,304 | 4,096 |
| 12 | `L12_s3_pw` | `(256, 4, 4)` | `(128, 4, 4)` | `1×1/s1/g1` | Không | `256` | 524,288 | 32,768 | 2,048 *(Save Skip)* |
| 13 | `L13_s4_exp` | `(128, 4, 4)` | `(256, 4, 4)` | `1×1/s1/g1` | Có | `128` | 524,288 | 32,768 | 4,096 |
| 14 | `L14_s4_dw` | `(256, 4, 4)` | `(256, 4, 4)` | `3×3/s1/g256` | Có | `9` | 36,864 | 2,304 | 4,096 |
| 15 | `L15_s4_pw` | `(256, 4, 4)` | `(128, 4, 4)` | `1×1/s1/g1` | Không | `256` | 524,288 | 32,768 | 2,048 *(+Res4)* |
| 16 | `L16_conv_sep` | `(128, 4, 4)` | `(256, 4, 4)` | `1×1/s1/g1` | Có | `128` | 524,288 | 32,768 | 4,096 |
| 17 | `L17_gdconv` | `(256, 4, 4)` | `(256, 1, 1)` | `4×4/s1/g256` | Không | `16` | 4,096 | 4,096 | 256 |
| 18 | `L18_linear_conv` | `(256, 1, 1)` | `(128, 1, 1)` | `1×1/s1/g1` | Không | `256` | 32,768 | 32,768 | 128 *(Emb 128-D)* |

---

## 4. Định dạng đóng gói sẵn cho RTL 8-PE (`packed_8pe/`)

Chạy `python pack_hw_8pe_mem.py` từ thư mục gốc repo để tạo và tự kiểm chứng Bit-Exact toàn bộ 18 tầng trong `packed_8pe/`:
- `input_hwc8_64b.mem`: `2,048` dòng × 64-bit hex (`32×32×16`, kênh `12..15 = 0`).
- `L01_wgt_64b.mem` .. `L18_wgt_64b.mem`: trọng số từng tầng đóng gói 64-bit (`8` kênh ra song song, tối đa `4,096` dòng = `32 KB`).
- `L01_prm_72b.mem` .. `L18_prm_72b.mem`: tham số từng tầng đóng gói 72-bit (`[71:40]=Bias | [39:8]=M | [7:0]=Alpha`).
- `L01_golden_64b.mem` .. `L18_golden_64b.mem`: đáp án chuẩn HWC-8 64-bit cho Testbench VHDL (`L09` và `L15` là đáp án sau Residual Add).
