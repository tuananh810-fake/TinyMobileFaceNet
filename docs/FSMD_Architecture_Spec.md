# Đặc Tả Thiết Kế FSMD (ASMD) — Bộ Tăng Tốc CNN TinyMobileFaceNet-32 (Full-INT8)

- **Tác giả:** Nguyễn Sỹ Tuấn Anh
- **Mô hình mục tiêu:** `TinyMobileFaceNet-32` (QAT Full-INT8, 97.07% LFW, 18 tầng `Conv2d`, 0 tầng BatchNorm)
- **Mục tiêu bước thiết kế:** Chốt hoàn toàn **FSMD (Finite State Machine with Datapath)** để tách sạch 1-1 sang **Datapath (Verilog)** và **FSM Controller (Verilog)**.

---

## 1. Kiến trúc tổng thể & Quy hoạch bộ nhớ (Memory Map)

Dựa trên bảng tiêu chí gốc `Hardware_Baseline_Spec.md`, các khối bộ nhớ nội (BRAM) được quy hoạch chính xác như sau:

| Khối bộ nhớ | Dung lượng | Độ rộng dữ liệu | Chức năng |
| :--- | :---: | :---: | :--- |
| **Ping RAM (Bank 0)** | **16 KB** | 8-bit / 64-bit (8 kênh song song) | Lưu ảnh vào `32×32×3` (3 KB) và Feature Map các tầng chẵn |
| **Pong RAM (Bank 1)** | **16 KB** | 8-bit / 64-bit (8 kênh song song) | Lưu Feature Map các tầng lẻ (tối đa 16 KB tại `L04`, `L10`) |
| **Skip RAM (Residual)** | **4 KB** (1 BRAM) | 8-bit | Lưu bản sao đầu ra `L06` (4 KB) và `L12` (2 KB) để không bị ghi đè trước khi cộng tắt ở `L09` và `L15` |
| **Weight RAM** | **210.31 KB** | 72-bit (9 × INT8) / 64-bit | Nạp từ `hardware_export/weights_int8.mem` |
| **Bias RAM** | **9.88 KB** | 32-bit (`INT32`) | Nạp từ `hardware_export/bias_int32.mem` |
| **Mult RAM (`M`)** | **9.88 KB** | 32-bit (`INT32`) | Nạp từ `hardware_export/requant_mult_int32.mem` (dịch cố định `>> 16`) |
| **PReLU RAM** | **1.69 KB** | 8-bit (`Q0.7 INT8`) | Nạp từ `hardware_export/prelu_q07.mem` (nhánh âm `>> 7`) |
| **Layer Config ROM** | **18 dòng** | ~128-bit/dòng | Chứa thông số cấu hình của 18 tầng trích từ `quant_params.json` |

> **Lưu ý thiết kế quan trọng (Skip RAM 4 KB):** Ở `stage2`, tầng `L08_s2_dw` ghi 8 KB vào lại Bank 0 (nơi đang chứa đầu ra 4 KB của `L06_s1_pw`). Việc bổ sung **1 khối Skip RAM 4 KB** giúp ghi song song đầu ra `L06`/`L12` mà không làm phức tạp bộ sinh địa chỉ của Ping-Pong RAM.

---

## 2. Cách ánh xạ 4 loại tầng lên mảng `9-DSP INT8 PE`

Mảng `9-DSP PE` hoạt động theo 4 chế độ (`pe_mode[1:0]`), không cần thay đổi phần cứng giữa các tầng:

| `pe_mode` | Loại tầng | Các tầng áp dụng | Cách cấp dữ liệu cho 9 PE mỗi chu kỳ | Số chu kỳ MAC / 1 pixel đầu ra |
| :---: | :--- | :--- | :--- | :---: |
| **`2'd0`** | **Standard Conv 3×3** | `L01_stem` (`C_in=3`) | 9 PE nhận trọn 1 cửa sổ `3×3` của 1 kênh `ic` | `3` chu kỳ (`ic = 0..2`) |
| **`2'd1`** | **Depthwise Conv 3×3** | `L02, L05, L08, L11, L14` | 9 PE nhận trọn 1 cửa sổ `3×3` của kênh `ic = oc` | **`1` chu kỳ duy nhất** |
| **`2'd2`** | **Pointwise Conv 1×1** | `L03, L04, L06, L07, L09, L10, L12, L13, L15, L16, L18` | Dùng **8 PE song song** tính 8 kênh `ic` cùng lúc (PE thứ 9 = 0), vì mọi `C_in` đều chia hết cho 8 (`32, 64, 128, 256`) | `C_in / 8` chu kỳ (`4, 8, 16, 32`) |
| **`2'd3`** | **GDConv 4×4** | `L17_gdconv` (`4×4 → 1×1`) | Dùng **8 PE song song**, chia 16 pixel `4×4` làm 2 nửa (8 pixel đầu + 8 pixel sau) | **`2` chu kỳ** (`step = 0, 1`) |

---

## 3. Sơ đồ trạng thái FSMD (8 trạng thái chuẩn tổng hợp RTL)

```mermaid
stateDiagram-v2
    [*] --> S_IDLE
    S_IDLE --> S_LOAD_CFG : start == 1
    S_LOAD_CFG --> S_INIT_ACC : cfg_ready
    S_INIT_ACC --> S_MAC_EXEC : acc <= bias_int32
    S_MAC_EXEC --> S_MAC_EXEC : !mac_done (acc += sum_9pe)
    S_MAC_EXEC --> S_POST_PROC : mac_done == 1
    S_POST_PROC --> S_WRITE_OUT : requant + prelu + res_add
    S_WRITE_OUT --> S_INIT_ACC : !layer_pixel_done
    S_WRITE_OUT --> S_NEXT_LAYER : layer_pixel_done == 1
    S_NEXT_LAYER --> S_LOAD_CFG : !all_layers_done
    S_NEXT_LAYER --> S_DONE : all_layers_done (layer_idx == 17)
    S_DONE --> S_IDLE : start == 0
```

---

## 4. Hoạt động chi tiết từng trạng thái (ASMD Operations)

| Trạng thái | Tác vụ trên Datapath (RTL Transfers) | Điều kiện chuyển trạng thái |
| :--- | :--- | :--- |
| **`S_IDLE`** | `done <= 0`, `layer_idx <= 0`, `bank_sel <= 0`. Chờ tín hiệu `start` sau khi CPU nạp xong ảnh `32×32×3` vào Bank 0 (Ping RAM). | `start == 1` $\to$ `S_LOAD_CFG` |
| **`S_LOAD_CFG`** | Đọc `Layer_ROM[layer_idx]` vào các thanh ghi cấu hình (`pe_mode, H_in, W_in, H_out, W_out, C_in, C_out, stride, pad, has_prelu, save_skip, has_res, w_base, b_base, m_base, p_base`). Reset `oc <= 0, oh <= 0, ow <= 0`. | Luôn chuyển sau 1 chu kỳ $\to$ `S_INIT_ACC` |
| **`S_INIT_ACC`** | Đọc `Bias_RAM[b_base + oc]` $\to$ nạp vào thanh ghi tích lũy 32-bit: `acc <= bias_int32`. Reset bộ đếm vòng lặp MAC: `step <= 0`. | Luôn chuyển sau 1 chu kỳ $\to$ `S_MAC_EXEC` |
| **`S_MAC_EXEC`** | Bộ sinh địa chỉ đọc 9 (hoặc 8) pixel `INT8` từ bank `bank_sel` (tự động chèn `0` nếu tọa độ nằm ngoài biên `padding = 1`) và đọc 9 (hoặc 8) trọng số từ `Weight_RAM`. Mảng 9 PE tính `mac_sum = Σ(p_i * w_i)` (INT32). Cộng dồn: `acc <= acc + mac_sum`, `step <= step + 1`. | `mac_done == 1` (`step == max_step - 1`) $\to$ `S_POST_PROC` |
| **`S_POST_PROC`** | 1) **Re-quantize:** `q = clamp((acc * Mult_RAM[m_base + oc] + 32768) >>> 16, -127, 127)`<br>2) **PReLU (nếu `has_prelu`):** nếu `q < 0` thì `q = (q * PReLU_RAM[p_base + oc]) >>> 7`<br>3) **Residual Add (nếu `has_res`):** đọc `x_skip = Skip_RAM[out_addr]`, tính `q = clamp((x_skip * m_skip + q * m_branch + 16384) >>> 15, -127, 127)` | Luôn chuyển (1–2 chu kỳ pipeline) $\to$ `S_WRITE_OUT` |
| **`S_WRITE_OUT`** | Ghi `q (INT8)` vào bank `~bank_sel` tại `out_addr(oc, oh, ow)`. Nếu `save_skip == 1`, ghi đồng thời vào `Skip_RAM[out_addr]`. Nếu `layer_idx == 17` (`L18`), xuất `q` ra thanh ghi/FIFO `Vector 128-D`. Tăng bộ đếm `(ow → oh → oc)`. | `layer_pixel_done == 1` $\to$ `S_NEXT_LAYER`<br>Ngược lại $\to$ `S_INIT_ACC` |
| **`S_NEXT_LAYER`** | Đảo chiều Ping-Pong: `bank_sel <= ~bank_sel`. Tăng `layer_idx <= layer_idx + 1`. | `layer_idx == 17` $\to$ `S_DONE`<br>Ngược lại $\to$ `S_LOAD_CFG` |
| **`S_DONE`** | Bật `done <= 1` báo hoàn tất trích xuất Vector 128-D (`INT8`). | `start == 0` $\to$ `S_IDLE` |

---

## 5. Bảng giao tiếp tín hiệu giữa FSM Controller và Datapath

### A. Tín hiệu điều khiển (`Control Signals`: FSM $\to$ Datapath)

| Tên tín hiệu | Độ rộng | Ý nghĩa |
| :--- | :---: | :--- |
| `cfg_load_en` | 1 bit | Nạp cấu hình tầng `layer_idx` từ Layer Config ROM |
| `layer_idx_inc` | 1 bit | Tăng `layer_idx` lên 1 khi xong tầng |
| `layer_idx_clr` | 1 bit | Reset `layer_idx = 0` về đầu mạng |
| `bank_toggle` | 1 bit | Đảo chiều đọc/ghi Ping-Pong RAM (`bank_sel <= ~bank_sel`) |
| `acc_load_bias` | 1 bit | Nạp `bias_int32` vào thanh ghi `acc` (`S_INIT_ACC`) |
| `acc_en` | 1 bit | Cho phép cộng dồn `acc <= acc + mac_sum` (`S_MAC_EXEC`) |
| `step_clr` / `step_inc` | 1 bit | Reset / tăng bộ đếm chu kỳ MAC (`step`) |
| `post_en` | 1 bit | Kích hoạt khối `post_process` (Requant + PReLU + Residual Add) |
| `out_we` | 1 bit | Cho phép ghi `q_out (INT8)` vào bank RAM đầu ra (`~bank_sel`) |
| `skip_we` | 1 bit | Cho phép ghi song song vào `Skip RAM` (tại `L06`, `L12`) |
| `coord_clr` / `coord_inc` | 1 bit | Reset / tăng bộ đếm tọa độ `(ow, oh, oc)` |
| `done` | 1 bit | Báo hoàn tất toàn bộ 18 tầng ra giao tiếp AXI-Lite |

### B. Tín hiệu trạng thái (`Status Signals`: Datapath $\to$ FSM)

| Tên tín hiệu | Độ rộng | Biểu thức logic |
| :--- | :---: | :--- |
| `mac_done` | 1 bit | `step == max_step - 1` (Mode 0: `2`, Mode 1: `0`, Mode 2: `C_in/8 - 1`, Mode 3: `1`) |
| `layer_pixel_done` | 1 bit | `(ow == W_out - 1) && (oh == H_out - 1) && (oc == C_out - 1)` |
| `all_layers_done` | 1 bit | `layer_idx == 5'd17` |

---

## 6. Bảng cấu hình ROM cho 18 tầng (khớp 100% `quant_params.json`)

| `layer_idx` | Tên tầng | `pe_mode` | `In (C,H,W)` | `Out (C,H,W)` | `S / P` | `PReLU` | `Save Skip` | `Res Add` | `max_step` |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `0` | `L01_stem` | `0` (3×3) | `(3, 32, 32)` | `(32, 16, 16)` | `2 / 1` | 1 | 0 | 0 | `3` |
| `1` | `L02_dw_stem_dw` | `1` (DW) | `(32, 16, 16)` | `(32, 16, 16)` | `1 / 1` | 1 | 0 | 0 | `1` |
| `2` | `L03_dw_stem_pw` | `2` (1×1) | `(32, 16, 16)` | `(32, 16, 16)` | `1 / 0` | 0 | 0 | 0 | `4` |
| `3` | `L04_s1_exp` | `2` (1×1) | `(32, 16, 16)` | `(64, 16, 16)` | `1 / 0` | 1 | 0 | 0 | `4` |
| `4` | `L05_s1_dw` | `1` (DW) | `(64, 16, 16)` | `(64, 8, 8)` | `2 / 1` | 1 | 0 | 0 | `1` |
| `5` | `L06_s1_pw` | `2` (1×1) | `(64, 8, 8)` | `(64, 8, 8)` | `1 / 0` | 0 | **1** | 0 | `8` |
| `6` | `L07_s2_exp` | `2` (1×1) | `(64, 8, 8)` | `(128, 8, 8)` | `1 / 0` | 1 | 0 | 0 | `8` |
| `7` | `L08_s2_dw` | `1` (DW) | `(128, 8, 8)` | `(128, 8, 8)` | `1 / 1` | 1 | 0 | 0 | `1` |
| `8` | `L09_s2_pw` | `2` (1×1) | `(128, 8, 8)` | `(64, 8, 8)` | `1 / 0` | 0 | 0 | **1 (s2)** | `16` |
| `9` | `L10_s3_exp` | `2` (1×1) | `(64, 8, 8)` | `(256, 8, 8)` | `1 / 0` | 1 | 0 | 0 | `8` |
| `10` | `L11_s3_dw` | `1` (DW) | `(256, 8, 8)` | `(256, 4, 4)` | `2 / 1` | 1 | 0 | 0 | `1` |
| `11` | `L12_s3_pw` | `2` (1×1) | `(256, 4, 4)` | `(128, 4, 4)` | `1 / 0` | 0 | **1** | 0 | `32` |
| `12` | `L13_s4_exp` | `2` (1×1) | `(128, 4, 4)` | `(256, 4, 4)` | `1 / 0` | 1 | 0 | 0 | `16` |
| `13` | `L14_s4_dw` | `1` (DW) | `(256, 4, 4)` | `(256, 4, 4)` | `1 / 1` | 1 | 0 | 0 | `1` |
| `14` | `L15_s4_pw` | `2` (1×1) | `(256, 4, 4)` | `(128, 4, 4)` | `1 / 0` | 0 | 0 | **1 (s4)** | `32` |
| `15` | `L16_conv_sep` | `2` (1×1) | `(128, 4, 4)` | `(256, 4, 4)` | `1 / 0` | 1 | 0 | 0 | `16` |
| `16` | `L17_gdconv` | `3` (4×4) | `(256, 4, 4)` | `(256, 1, 1)` | `1 / 0` | 0 | 0 | 0 | `2` |
| `17` | `L18_linear_conv` | `2` (1×1) | `(256, 1, 1)` | `(128, 1, 1)` | `1 / 0` | 0 | 0 | 0 | `32` |

---

## 7. Bước kế tiếp sau FSMD
Từ tài liệu FSMD này, việc viết Verilog được tách thẳng thành 2 phần độc lập hoàn toàn khớp dây:
1. **`Datapath`:** `pe_array_9mac.v` + `post_process.v` + `addr_gen.v` + `memory_subsystem.v` (Ping/Pong/Skip/Weight/Bias/Mult/PReLU RAM).
2. **`FSM Controller`:** `controller_fsm.v` (đúng 8 trạng thái `S_IDLE .. S_DONE` ở Mục 3 & 4).
