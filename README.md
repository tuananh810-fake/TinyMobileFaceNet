# TinyMobileFaceNet: Ultra-Lightweight Face Recognition & FPGA Accelerator (ZERO7 Spartan-7)

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.8+-3776AB?style=for-the-badge&logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/PyTorch-2.0+-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" />
  <img src="https://img.shields.io/badge/FPGA-Spartan--7%20XC7S25-111827?style=for-the-badge" />
  <img src="https://img.shields.io/badge/RTL-100%20MHz%20·%2010%20DSP48E1-0F766E?style=for-the-badge" />
  <img src="https://img.shields.io/badge/Full%20INT8%20LFW-97.43%25-blue?style=for-the-badge" />
  <img src="https://img.shields.io/badge/ROC%20AUC-0.9963-purple?style=for-the-badge" />
  <img src="https://img.shields.io/badge/License-MIT-green?style=for-the-badge" />
</p>

Tác giả: **Nguyễn Sỹ Tuấn Anh** ([@tuananh810-fake](https://github.com/tuananh810-fake))

**TinyMobileFaceNet** là hệ thống nhận diện và xác thực khuôn mặt siêu nhẹ (*Face Verification*) thiết kế đồng bộ từ mô hình học sâu đến phần cứng **RTL VHDL** cho bo mạch **ZERO7 — AMD Spartan-7 (`XC7S25CSGA225-1`)** kết nối trực tiếp với **Raspberry Pi 5** qua giao tiếp **SPI Mode 0** (**Zero FPGA External DDR**, nạp trọng số từng tầng qua `Weight Buffer 32 KB`, **100% Integer-Only INT8 Bit-Exact**).

---

## 🌟 Đặc điểm kỹ thuật cốt lõi (Phiên bản v4 Space-to-Depth)

- **Đầu vào Hybrid Space-to-Depth:** `112 × 112` $\xrightarrow{\text{INTER\_AREA}}$ `64 × 64 × 3` $\xrightarrow{\text{Space-to-Depth (r=2)}}$ **`32 × 32 × 12`** (`12.00 KB`, đệm 0 thành `16` kênh = `16.00 KB` theo chuẩn bộ nhớ `HWC-8` 64-bit, nằm gọn trong Ping-Pong RAM `16 KB`/bank — **0 tốn thêm BRAM, 0 tốn thêm DSP48E1**).
- **Lõi tăng tốc CNN (`tmfn_top` @ `100 MHz`):**
  - Tổng phép tính: **`6,422,528 MACs` (`6.42 MMACs`)** trên 18 tầng `Conv2d` (0 tầng BatchNorm sau *Zero-BN Folding*).
  - Kiến trúc tính toán: **`8 PE` song song theo kênh ra (`OC_PAR = 8`, hiệu suất sử dụng PE 100% trên mọi tầng) + `2 DSP` hậu xử lý Pipeline 4 tầng** = **`10/80 DSP48E1 (12.5%)`**.
  - Bộ nhớ nội chip (`XC7S25`): `Ping-Pong RAM` (`2 × 16 KB = 8.0`) + `Weight Buffer` (`32 KB = 8.0`) + `Param Buffer` (`512 × 72b = 1.0`) + `Skip RAM` (`4 KB = 1.0`) = **`18.0/45 RAMB36E1 (40.0%)`** *(Vivado tối ưu vật lý: `17.5/45` BRAM)*.
  - Hiệu năng đo thực tế trên GHDL: **`1,016,617` chu kỳ ≈ `10.17 ms` @ `100 MHz` (`~98.4 FPS` compute-only)**, **khớp Bit-Exact `128/128` byte Embedding (`0` sai lệch)**.
- **Cầu nối Host Bridge (`tmfn_host_bridge` — Raspberry Pi 5 ↔ ZERO7):**
  - Rút gọn **280 dây** nội bộ của lõi `tmfn_top` xuống **4 dây SPI Mode 0** (`A8/A6/A7/D9`) + **2 chân bắt tay GPIO sạch** (`C8/D8`) trên Header 40-pin `J6` của bo ZERO7 (`CLK20M` chân `B13` $\xrightarrow{\text{MMCM }\times 5}$ `100 MHz`).
  - Kiến trúc **12 trạng thái (4-bit, 0 Latch)**, **6 khối Datapath**, **3-FF CDC (`ASYNC_REG`)**, **Shared Packer 72-bit**, tiêu thụ **`~191 FF · ~184 LUT (< 1.3% chip) · 0 BRAM · 0 DSP`**.
  - Kiểm chứng mô phỏng chuẩn chu kỳ bằng Python (`sim/verify_host_bridge_fsmd.py`): **6/6 bài kiểm thử PASS**, **100% Bit-Exact `128/128 B`** trên dữ liệu 18 tầng thật, tốc độ toàn hệ thống **`~8.8 FPS`** tại SPI `20 MHz` an toàn (nhờ kỹ thuật bù trễ CDC `tx_shift` trên `sclk_rise`).
- **Dung lượng tham số Full-INT8 (Zero-BN, nạp từng tầng từ DRAM Pi 5):**
  - Trọng số `Conv2d` (`INT8`): **217,952 B (`212.84 KB`)** *(tầng lớn nhất `32.0 KB`)*
  - Hệ số `PReLU` (`Q0.7 INT8`, `>> 7`): **1,728 B (`1.69 KB`)**
  - Hằng số `Bias` (`INT32`): **2,528 giá trị (`9.88 KB`)** · Hệ số tái lượng tử hóa `M` (`INT32`, `>> 16`): **2,528 giá trị (`9.88 KB`)**

---

## 📊 Kết quả kiểm thử trên chuẩn LFW (10-Fold, 6,000 cặp ảnh)

| Phiên bản mô hình | Kiểu số học | 10-Fold Accuracy | ROC AUC | EER (%) | Threshold |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Bản v1 (No-BN + Haar Cascade, `32×32×3`) | FP32 | 90.45% | 0.9603 | 10.12% | 0.272 |
| Bản v2 Folded-BN (RetinaFace + RKD, `32×32×3`) | FP32 | 96.68% ± 0.83% | 0.9945 | 3.22% | 0.243 |
| Bản v3 QAT Full-INT8 (`32×32×3`, Bit-True Golden) | Full-INT8 | 97.07% ± 0.78% | 0.9941 | 3.27% | 0.240 |
| **Bản v4 Space-to-Depth (`32×32×12`, FP32)** | **FP32** | **97.98% ± 0.63%** | **0.9970** | **2.27%** | **0.248** |
| **🏆 Bản v4 Space-to-Depth (`32×32×12`, Bit-True Golden)** | **Full-INT8** | **97.43% ± 0.45%** | **0.9963** | **2.70%** | **0.242** |

<p align="center">
  <img src="docs/report_s2d_int8_final.png" alt="Space-to-Depth Full-INT8 LFW Benchmark Report" width="90%"/>
</p>

---

## 🗂️ Cấu trúc dự án

```text
TinyMobileFaceNet/
├── rtl/                                # Mã nguồn RTL VHDL tổng hợp được (11 tệp: tmfn_top + tmfn_host_bridge + tmfn_system_top)
├── tb/                                 # Testbench tự kiểm tra (tb_tmfn_full.vhd, tb_host_bridge.vhd, tb_system_top_smoke.vhd)
├── scripts/                            # Script Tcl tạo IP Vivado Clocking Wizard MMCM (20 MHz -> 100 MHz)
│   └── create_clk_wiz_100m.tcl
├── sim/                                # Bộ mô phỏng kiểm chứng chuẩn chu kỳ 100 MHz bằng Python
│   └── verify_host_bridge_fsmd.py      # Kiểm thử FSMD/Datapath/FSM Host Bridge (6/6 PASS, 128/128 B)
├── constraints/                        # Tệp ràng buộc Vivado XDC cho Spartan-7 XC7S25CSGA225-1
│   ├── xc7s25_100mhz.xdc               # Ràng buộc OOC 100 MHz cho lõi tmfn_top
│   └── Zero7_tmfn.xdc                  # Ánh xạ chân vật lý bo ZERO7 (CLK20M B13 + J6 SPI0 + GPIO)
├── docs/                               # Toàn bộ báo cáo kỹ thuật (PDF + LaTeX) & sơ đồ kiến trúc
│   ├── host_bridge_rpi5/               # Báo cáo 19 trang & 4 sơ đồ Host Bridge (Dataflow/FSMD/Datapath/FSM)
│   ├── latex_rtl_report_100mhz/        # Báo cáo 28 trang thiết kế RTL 100 MHz (10 DSP48E1, Pipeline 1+2)
│   ├── editorial_diagrams/             # Bộ 3 sơ đồ lõi V2 (Datapath, FSMD, FSM 16 trạng thái, PNG/SVG)
│   ├── FSMD_Architecture_Spec.md       # Đặc tả kiến trúc FSMD 16 trạng thái & Layer Config ROM 18 tầng
│   ├── Cam_Nang_CNN_Va_Graph_TinyMobileFaceNet.md
│   ├── Bao_Cao_Cap_Nhat_TinyMobileFaceNet_S2D_INT8.pdf
│   └── Kiem_Tra_Tinh_Tin_Cay_TinyMobileFaceNet.pdf
├── s2d_training_workspace/             # Trọng số tốt nhất v4 S2D, lịch sử train & gói .mem packed_8pe/
├── hardware_export/                    # Gói phần cứng cơ sở v3 (32×32×3, đối chiếu tiến hóa)
├── weights/                            # Trọng số đối chiếu v2/v3 (FP32, Folded-BN, QAT)
├── dataset/                            # pairs.txt (6,000 cặp LFW) & hướng dẫn chuẩn bị dữ liệu
├── pack_hw_8pe_mem.py                  # Đóng gói trọng số 64b HWC-8 / 72b Param & kiểm chứng Bit-Exact
├── tiny_mobilefacenet.py               # Định nghĩa kiến trúc PyTorch (Zero-BN Folding)
├── train_s2d_parallel_fp32_int8.py     # Huấn luyện song song v4 S2D FP32 & QAT Full-INT8
├── train_qat_int8.py                   # Huấn luyện QAT Full-INT8 bản v3
├── train_lfw_distill.py                # Chưng cất tri thức (Cosine + RKD)
├── evaluate_benchmark.py               # Đánh giá 10-Fold LFW, vẽ ROC & EER
├── dataset_manager.py                  # Thu thập khuôn mặt webcam & xuất cơ sở dữ liệu
├── camera_demo.py                      # Demo nhận diện khuôn mặt thời gian thực qua webcam
└── face_system.py                      # Lớp tiện ích nạp mô hình & so khớp Cosine
```

---

## ⚙️ Kiểm chứng RTL (GHDL) & Cầu nối Host Bridge (Python)

### 1. Kiểm chứng lõi `tmfn_top` Bit-Exact 18 tầng (GHDL)
- **Mã nguồn RTL (`rtl/`):** [tmfn_pkg.vhd](rtl/tmfn_pkg.vhd), [tmfn_bram_subsys.vhd](rtl/tmfn_bram_subsys.vhd), [tmfn_data_router.vhd](rtl/tmfn_data_router.vhd), [tmfn_pe_array_8dsp.vhd](rtl/tmfn_pe_array_8dsp.vhd), [tmfn_post_proc_2dsp.vhd](rtl/tmfn_post_proc_2dsp.vhd), [tmfn_agu_rom.vhd](rtl/tmfn_agu_rom.vhd), [tmfn_out_pack.vhd](rtl/tmfn_out_pack.vhd), [tmfn_controller.vhd](rtl/tmfn_controller.vhd), [tmfn_top.vhd](rtl/tmfn_top.vhd)
- **Testbench & Ràng buộc:** [tb/tb_tmfn_full.vhd](tb/tb_tmfn_full.vhd) · [constraints/xc7s25_100mhz.xdc](constraints/xc7s25_100mhz.xdc)

```bash
# 1. Đóng gói dữ liệu sang chuẩn 64-bit HWC-8 / 72-bit Param và tự kiểm chứng 18 tầng bằng Python
python pack_hw_8pe_mem.py

# 2. Biên dịch & chạy mô phỏng toàn mạng 18 tầng trên GHDL (khuyến nghị đường dẫn không dấu)
ghdl -a --std=93c rtl/tmfn_pkg.vhd rtl/tmfn_bram_subsys.vhd rtl/tmfn_data_router.vhd \
  rtl/tmfn_pe_array_8dsp.vhd rtl/tmfn_post_proc_2dsp.vhd rtl/tmfn_agu_rom.vhd \
  rtl/tmfn_out_pack.vhd rtl/tmfn_controller.vhd rtl/tmfn_top.vhd tb/tb_tmfn_full.vhd
ghdl -e --std=93c tb_tmfn_full
ghdl -r --std=93c tb_tmfn_full
```

### 2. Kiểm chứng cầu nối `tmfn_host_bridge` & Khối đỉnh `tmfn_system_top` (Raspberry Pi 5 ↔ ZERO7 SPI Mode 0)
- **Mã nguồn RTL & Vivado MMCM:** [rtl/tmfn_host_bridge.vhd](rtl/tmfn_host_bridge.vhd), [rtl/tmfn_system_top.vhd](rtl/tmfn_system_top.vhd), [scripts/create_clk_wiz_100m.tcl](scripts/create_clk_wiz_100m.tcl) (`20 MHz → 100 MHz` MMCM), [constraints/Zero7_tmfn.xdc](constraints/Zero7_tmfn.xdc) (`CLK20M = B13`, SPI0 `A8/A6/A7/D9`, bắt tay `C8/D8/C9`, nút/LED `R4/R3/R2`).
- **Testbench GHDL (VHDL-93):** [tb/tb_host_bridge.vhd](tb/tb_host_bridge.vhd) (**9/9 PASS**, `0/128` byte embedding lỗi) và [tb/tb_system_top_smoke.vhd](tb/tb_system_top_smoke.vhd) (**PASS** bắt tay SPI ↔ `tmfn_host_bridge` ↔ `tmfn_top`).
- **Chạy kiểm thử VHDL trên GHDL & mô phỏng chuẩn chu kỳ 100 MHz bằng Python:**

```bash
# 1. Mô phỏng RTL VHDL cho Host Bridge & tích hợp tmfn_system_top trên GHDL (khuyến nghị đường dẫn không dấu)
ghdl -a --std=93c rtl/tmfn_pkg.vhd rtl/tmfn_agu_rom.vhd rtl/tmfn_bram_subsys.vhd \
  rtl/tmfn_controller.vhd rtl/tmfn_data_router.vhd rtl/tmfn_out_pack.vhd \
  rtl/tmfn_pe_array_8dsp.vhd rtl/tmfn_post_proc_2dsp.vhd rtl/tmfn_top.vhd \
  rtl/tmfn_host_bridge.vhd rtl/tmfn_system_top.vhd tb/tb_host_bridge.vhd tb/tb_system_top_smoke.vhd
ghdl -e --std=93c tb_host_bridge && ghdl -r --std=93c tb_host_bridge --stop-time=500us
ghdl -e --std=93c tb_system_top_smoke && ghdl -r --std=93c tb_system_top_smoke --stop-time=500us

# 2. Mô phỏng chuẩn chu kỳ 100 MHz + quét pha/tần số SPI bằng Python
python sim/verify_host_bridge_fsmd.py
```

Kết quả xác thực: **6/6 PASS** — đúng `9/9` Opcode (`0x01..0x09`), xung `Ext_RST_o / Load_Done_o = 8 clk (80 ns)`, **khớp 100% Bit-Exact `128/128 B` (`L18_golden_64b.mem`)** trên toàn bộ 18 tầng thật, phủ `12/12` trạng thái FSM, chịu lỗi tiêm opcode lạ / ngắt `CS_n` giữa chừng và chạy sạch `10/10` độ lệch pha `0..9 ns` tại SPI `20 MHz`.

<p align="center">
  <img src="docs/host_bridge_rpi5/hb_fig1_dataflow.png" alt="Host Bridge Raspberry Pi 5 to ZERO7 Dataflow" width="92%"/>
</p>

---

## 🚀 Cài đặt & Chạy phần mềm nhận diện khuôn mặt

### 1. Cài đặt môi trường
```bash
git clone https://github.com/tuananh810-fake/TinyMobileFaceNet.git
cd TinyMobileFaceNet
pip install -r requirements.txt
```

### 2. Đánh giá độ tin cậy (Benchmark LFW)
```bash
python evaluate_benchmark.py
```
*(Nếu chưa tải bộ ảnh LFW theo [dataset/README.md](dataset/README.md), script sẽ tự động sinh dữ liệu kiểm thử để xác minh pipeline.)*

### 3. Đăng ký khuôn mặt & Chạy Webcam Demo
```bash
# Thu thập 25 ảnh từ webcam (Space: chụp, Q: thoát) -> Cắt mặt -> Xuất database
python dataset_manager.py --collect --name MyName --count 25
python dataset_manager.py --process
python dataset_manager.py --export-db

# Nhận diện khuôn mặt thời gian thực (Khung XANH: Đúng danh tính · Khung ĐỎ: Unknown)
python camera_demo.py
```

### 4. Huấn luyện trên Google Colab
Sử dụng notebook [TinyMobileFaceNet_LFW_Colab_Training.ipynb](TinyMobileFaceNet_LFW_Colab_Training.ipynb) để tải LFW và chưng cất tri thức trực tiếp trên GPU miễn phí của Google Colab.

---

## 📄 Báo cáo kỹ thuật & Sơ đồ kiến trúc

- **Báo cáo thiết kế Host Bridge `tmfn_host_bridge` (Raspberry Pi 5 ↔ ZERO7 SPI Mode 0, 19 trang, PDF + LaTeX):**
  👉 [Bao_Cao_Thiet_Ke_Host_Bridge_RPi5_SPI_ZERO7.pdf](docs/host_bridge_rpi5/Bao_Cao_Thiet_Ke_Host_Bridge_RPi5_SPI_ZERO7.pdf)
  · Sơ đồ: [Dataflow](docs/host_bridge_rpi5/hb_fig1_dataflow.png) · [FSMD 12 bước](docs/host_bridge_rpi5/hb_fig2_fsmd.png) · [Datapath 6 khối](docs/host_bridge_rpi5/hb_fig3_datapath.png) · [FSM 12 trạng thái](docs/host_bridge_rpi5/hb_fig4_fsm.png) *(kèm tệp nguồn `.drawio` trong `docs/host_bridge_rpi5/`)*
- **Báo cáo thiết kế hướng dẫn RTL lõi 100 MHz (28 trang, 8 PE + 2 Post-Proc = 10 DSP48E1, Pipeline Cấp 1+2, PDF + LaTeX):**
  👉 [Bao_Cao_Thiet_Ke_RTL_TinyMobileFaceNet_100MHz.pdf](docs/latex_rtl_report_100mhz/Bao_Cao_Thiet_Ke_RTL_TinyMobileFaceNet_100MHz.pdf)
- **Bộ 3 sơ đồ kiến trúc lõi V2 @ 100 MHz (PNG/SVG):**
  👉 [Datapath V2](docs/editorial_diagrams/tmfn_datapath_v2_editorial.png) · [FSMD V2](docs/editorial_diagrams/tmfn_fsmd_v2_editorial.png) · [FSM V2 (16 trạng thái)](docs/editorial_diagrams/tmfn_fsm_v2_editorial.png)
- **Đặc tả FSMD 16 trạng thái & Bảng Layer Config ROM 18 tầng:**
  👉 [docs/FSMD_Architecture_Spec.md](docs/FSMD_Architecture_Spec.md) · [Hardware_Baseline_Spec_S2D.md](s2d_training_workspace/hardware_export_s2d/Hardware_Baseline_Spec_S2D.md)
- **Báo cáo nâng cấp Space-to-Depth & Full-INT8 (7 trang) · Báo cáo kiểm tra tính tin cậy · Cẩm nang CNN:**
  👉 [Bao_Cao_Cap_Nhat_TinyMobileFaceNet_S2D_INT8.pdf](docs/Bao_Cao_Cap_Nhat_TinyMobileFaceNet_S2D_INT8.pdf) · [Kiem_Tra_Tinh_Tin_Cay_TinyMobileFaceNet.pdf](docs/Kiem_Tra_Tinh_Tin_Cay_TinyMobileFaceNet.pdf) · [Cam_Nang_CNN_Va_Graph_TinyMobileFaceNet.md](docs/Cam_Nang_CNN_Va_Graph_TinyMobileFaceNet.md)

---

## 📜 Giấy phép & Trích dẫn
- Phát hành theo giấy phép **[MIT License](LICENSE)**.
- Kế thừa kiến trúc từ công trình:
  > Sheng Chen, Yang Liu, Xiang Gao, Zhen Han. *"MobileFaceNets: Efficient CNNs for Accurate Real-Time Face Verification on Mobile Devices"*, Biometrics Council, IEEE, 2018.
