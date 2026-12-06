# Đặc Tả Thiết Kế FSMD (ASMD) — Bộ Tăng Tốc CNN TinyMobileFaceNet-S2D (Full-INT8, 8 PE @ 100 MHz)

- **Tác giả:** Nguyễn Sỹ Tuấn Anh
- **Phần cứng mục tiêu:** **AMD Spartan-7 `XC7S25CSGA225-1`** (`80 DSP48E1`, `45 RAMB36E1`, `F_clk = 100 MHz`)
- **Mô hình mục tiêu:** `TinyMobileFaceNet-S2D` (v4 Space-to-Depth `32×32×12`, Bit-True Full-INT8, `97.43% ± 0.45%` LFW, 18 tầng `Conv2d`, 0 tầng BatchNorm, `6,422,528 MACs`)
- **Tài nguyên chốt:** **`10/80 DSP48E1 (12.5%)`** (`8 PE` MAC song song theo kênh ra + `2 DSP` hậu xử lý tách khối) · **`18.0/45 RAMB36E1 (40.0%)`** · **Độ trễ lõi `10.17 ms` (`1,016,652` chu kỳ @ `100 MHz`, `~98.4 FPS`)**

---

## 1. Vì sao chốt mảng `8 PE` (`OC_PAR = 8`) thay cho mảng `9 PE` (`3×3`)?

Phân tích định lượng trực tiếp trên `s2d_training_workspace/hardware_export_s2d/quant_params.json` (`6,422,528 MACs`) chỉ ra nhược điểm của kiến trúc `9 PE` sơ khai:
1. **PE thứ 9 nhàn rỗi tới `83.86%` tổng thời gian MAC:** Chỉ `6/18` tầng (`L01` + 5 tầng `DW 3×3`, chiếm `17.79%` MACs / `16.14%` thời gian) dùng đủ 9 PE; còn `12/18` tầng (`11` tầng `PW 1×1` + `L17 GDConv`, chiếm `82.21%` MACs / `83.86%` thời gian) buộc phải tắt PE thứ 9 (`PE#9 = 0`). Thêm PE thứ 9 chỉ rút ngắn được `0.16 ms` (`1.98%`) chu kỳ MAC thuần (`8.03 ms → 7.87 ms`) nhưng buộc dùng bus Weight 72-bit và Line Buffer `3×3` phức tạp.
2. **Hiệu suất 100% tuyệt đối với `8 PE` (`OC_PAR = 8`):** Mọi tầng `L01..L18` đều có `C_out ∈ {32, 64, 128, 256}` chia hết cho 8. Tám khối `DSP48E1` tính song song 8 kênh ra độc lập và tự tích lũy vào thanh ghi `PREG` 48-bit nội bộ của từng DSP (**0 cây bộ cộng LUT ngoài, 100% hiệu suất PE trên mọi tầng**).
3. **Tách riêng `2 DSP48E1` cho `Post_Proc_2DSP`:** Tránh MUX chia sẻ thời gian trước cổng `A/B` của `DSP48E1`, cắt gọn đường găng bằng Pipeline 4 tầng (`P1→P4`) để đóng timing sạch ở `100 MHz` (tổng `8 + 2 = 10/80 DSP48E1`, mới chiếm `12.5%` chip).

---

## 2. Quy hoạch bộ nhớ nội chip (`18.0 / 45 RAMB36E1 = 40.0%`)

Nhờ cơ chế **nạp trọng số & tham số từng tầng** (*Per-Layer Streaming Load*) từ Raspberry Pi 5 và tổ chức dữ liệu **`HWC-8` 64-bit** (8 kênh `INT8` liền kề/từ; đệm kênh đầu vào `L01` từ `12 → 16` để mọi `H, W, C/8` đều là lũy thừa của 2 $\to$ AGU **0 bộ nhân**):

| Khối bộ nhớ | Dung lượng | Tài nguyên (`RAMB36E1`) | Cấu trúc & Chức năng |
| :--- | :---: | :---: | :--- |
| **Ping-Pong BRAM (Bank A + B)** | **`2 × 16 KB`** | **`8.0`** (`4 + 4`) | SDP `2048 × 64-bit`/bank (sync read 1-clk, No-Reset). Bank A nhận ảnh S2D đệm 16 kênh (`16 KB`); hai bank đảo vai trò sau mỗi tầng (`L04` max `16 KB`). |
| **Weight Buffer (Per-Layer)** | **`32.0 KB`** | **`8.0`** | SDP `4096 × 64-bit` (`8 × INT8`/từ, sync read 1-clk, No-Reset). Nạp mới từng tầng từ Host (`max = 32,768 B` tại `L12, L13, L15, L16, L18`). |
| **Param Buffer (Packed 72-bit)** | **`4.5 KB`** | **`1.0`** | SDP `512 × 72-bit` native: `[71:40]=Bias(32b)`, `[39:8]=M(32b)`, `[7:0]=alpha_Q0.7(8b)`. Đọc đủ 3 tham số trong **1 chu kỳ**. |
| **Skip BRAM (Residual)** | **`4.0 KB`** | **`1.0`** | SDP `512 × 64-bit`. Lưu bản sao `L06` (`4 KB`) cho `L09` (Res Stage 2), sau đó tái dùng lưu `L12` (`2 KB`) cho `L15` (Res Stage 4). |
| **Layer Config ROM** | **`18 × 64-bit`** | **`0`** (LUT) | Lưu sẵn `shW_in, shC_in, shW_out, shC_out, mac_steps, pe_mode, has_prelu, has_res, res_sel, save_skip, is_L18`. |
| **Emb_Out_Buf (L18)** | **`128 B`** | **`0`** (LUTRAM) | `16 × 64-bit` Dual-Port Distributed RAM lưu vector 128-D cuối để Host đọc qua `Emb_Addr_i(3:0)`. |

---

## 3. Hai chế độ định tuyến dữ liệu (`pe_mode` 1-bit) lên mảng `PE_Array_8DSP`

Thay vì 4 mode và Line Buffer `3×3`, `Data Router Mux` chỉ cần **1 bit `pe_mode`** + cờ biên `is_pad_d1`:

| `pe_mode` | Loại tầng áp dụng | Cách cấp `8 × INT8` vào `PE_Array_8DSP` mỗi chu kỳ | `mac_steps` / nhóm 8 kênh (`ocg`) |
| :---: | :--- | :--- | :---: |
| **`'0'`** | **Std Conv `3×3` (`L01`) & Pointwise `1×1` (11 tầng)** | Chọn 1 byte `sub_ic_d1` từ từ `Act_64b`, quảng bá (`1B → 8`) vào cả 8 DSP; mỗi DSP nhân với 1 trọng số riêng trong `Wgt_64b` (8 kênh ra `oc` song song). | `L01`: `108` (`3×3×12`)<br>`PW 1×1`: `C_in` (`32, 64, 128, 256`) |
| **`'1'`** | **Depthwise `3×3` (5 tầng) & GDConv `4×4` (`L17`)** | Tách trực tiếp 8 byte (`8B`) từ `Act_64b` vào 8 làn DSP tương ứng 8 kênh song song (`oc = ic`). | `DW 3×3`: `9`<br>`GDConv 4×4`: `16` |

*(Khi `is_pad_d1 = '1'`, Router xuất `0` cho cả 8 làn — Auto Zero-Padding không tốn chu kỳ.)*

---

## 4. Kiến trúc Pipeline Cấp 1 + 2 đạt `100 MHz` (`10 DSP48E1`)

1. **Đường ống MAC 3 tầng (`PE_Array_8DSP` — `8 DSP48E1`, tổng `N + 2` chu kỳ):**
   - **M1 (`< 4.5 ns`):** `AGU` tính `act_addr`, `w_addr`, `is_pad_0`, `sub_ic_0` bằng dịch bit thuần (`0` bộ nhân).
   - **M2 (`< 6.8 ns`):** `Ping-Pong BRAM` & `Weight Buffer` đọc đồng bộ 1-clk $\to$ `Data Router Mux` $\to$ thanh ghi tích nội bộ **`MREG[0..7]`** trong `8 DSP48E1` (đồng bộ qua `Pipe_Delay_Reg` trễ 1–2 nhịp cho `v_m1`, `v_m2`).
   - **M3 (`< 2.5 ns`):** Tích lũy nội bộ **`PREG[k] <= PREG[k] + MREG[k]`** (`48-bit`) khi `PE_en='1' and v_m2='1'`.
2. **Đường ống Hậu xử lý 4 tầng Bit-Exact (`Post_Proc_2DSP` — `2 DSP48E1 + ~40 LUT`, tổng `8 + 3 = 11` chu kỳ cho 8 làn):**
   - **P1 (`< 4.5 ns`):** `8×1 Mux` chọn `PREG[lane]` chốt vào `R_P1`, đồng bộ 1-clk với `Param Buffer` (`Bias, M, α`) và `Skip BRAM`.
   - **P2 (`< 5.5 ns`):** `acc_b = acc_r + Bias` (chứng minh $|acc_b| < 2^{22} \le 25\text{-bit}$, $M \le 2914 < 2^{12} \le 18\text{-bit}$) $\to$ **`DSP #9`** tính `prod_9 = acc_b * M` vào `MREG_9`; song song bộ nhân hằng LUT tính `skip_term = x_skip * m_skip` (`25491` cho `L09`, `18689` cho `L15`) vào `R_P2`.
   - **P3 (`≈ 7.5–8.5 ns`):** `SymRoundShift(prod_9, 16)` (làm tròn đối xứng khỏi 0) $\to$ **`DSP #10`** thực thi loại trừ theo tầng:
     - Nếu `has_prelu='1'` và `y_req < 0`: `(y_req * alpha_Q0.7) >>> 7` (trước Clamp).
     - Nếu `has_res='1'`: `x_br = Clamp[-127,+127](y_req)` trước, rồi tính `x_br * m_branch + skip_term` (`23713` cho `L09`, `30109` cho `L15`).
     - Các tầng tuyến tính (`L03, L06, L12, L17, L18`): truyền thẳng `y_req` vào `R_P3`.
   - **P4 (`< 4.0 ns`):** Nếu `has_res='1'` áp dụng `SymRoundShift(y_p3, 15)` $\to$ `Clamp[-127,+127]` $\to$ ghi byte thứ `lane_d3` vào `Out_Pack_Reg` (`64-bit`).

---

## 5. Sơ đồ trạng thái FSMD / FSM (`16 trạng thái`, mã hóa 4-bit `"0000"–"1111"`)

Toàn bộ lõi chạy **đồng bộ 1 miền xung nhịp `CLK = 100 MHz`**; các tín hiệu từ Host (`Start_i`, `Load_Done_i`, `Ext_RST_i`) qua **2-FF Synchronizer (`ASYNC_REG="TRUE"`)** + bắt cạnh lên `Load_Done_rise`.

```mermaid
stateDiagram-v2
    [*] --> S_RESET : RST_sync=1
    S_RESET --> S_WAIT_START : 1 clk
    S_WAIT_START --> S_WAIT_START : !Start_sync (Img_sel=1)
    S_WAIT_START --> S_INIT_NET : Start_sync=1
    S_INIT_NET --> S_LOAD_CFG : 1 clk
    S_LOAD_CFG --> S_WAIT_LOAD : Cfg_ld, Load_Req_o=1
    S_WAIT_LOAD --> S_WAIT_LOAD : !Load_Done_rise
    S_WAIT_LOAD --> S_CLR_ACC : Load_Done_rise=1
    S_CLR_ACC --> S_MAC_RUN : 1 clk
    S_MAC_RUN --> S_MAC_RUN : !Mac_done (1 clk/MAC)
    S_MAC_RUN --> S_MAC_FLUSH : Mac_done=1
    S_MAC_FLUSH --> S_MAC_FLUSH : !Flush2_done (2 clk)
    S_MAC_FLUSH --> S_POST_RUN : Flush2_done=1
    S_POST_RUN --> S_POST_RUN : !Post_done (8 lanes)
    S_POST_RUN --> S_POST_FLUSH : Post_done=1
    S_POST_FLUSH --> S_POST_FLUSH : !Flush3_done (3 clk)
    S_POST_FLUSH --> S_WRITE_OUT : Flush3_done=1
    S_WRITE_OUT --> S_CHK_LAYER : Out_we, Coord++
    S_CHK_LAYER --> S_CLR_ACC : !Layer_done
    S_CHK_LAYER --> S_SWAP_BANK : Layer_done=1
    S_SWAP_BANK --> S_CHK_ALL : Bank_tgl=1
    S_CHK_ALL --> S_LOAD_CFG : !All_done (Layer_idx++)
    S_CHK_ALL --> S_DONE : All_done (idx==17)
    S_DONE --> S_WAIT_DROP : Done_o=1
    S_WAIT_DROP --> S_WAIT_DROP : Start_sync=1
    S_WAIT_DROP --> S_RESET : Start_sync=0
```

### Bảng chuyển trạng thái & Tín hiệu điều khiển (1-chu-kỳ/MAC, Latch-Free VHDL-2008)

| Bước | Mã 4b | Tên trạng thái | Tín hiệu Control tích cực (`:= '1'`) | Điều kiện chuyển trạng thái |
| :---: | :---: | :--- | :--- | :--- |
| `1` | `"0000"` | `S_RESET` | `Reg_clr`, `Pipe_clr` (`Done_o:='0'`, `Load_Req_o:='0'`) | $\to$ `"0001"` |
| `2` | `"0001"` | `S_WAIT_START` | `Img_sel` (Host nạp ảnh S2D vào Bank A) | `Start_sync='1'` $\to$ `"0010"` |
| `3` | `"0010"` | `S_INIT_NET` | `Layer_clr`, `Bank_clr` | $\to$ `"0011"` |
| `4` | `"0011"` | `S_LOAD_CFG` | `Cfg_ld`, `Coord_clr`, `Load_Req_o` (`w/p_wr_clr<=Cfg_ld`) | $\to$ `"0100"` |
| `5` | `"0100"` | `S_WAIT_LOAD` | `Load_Req_o` (nhận `Wgt/Prm_Valid_i`) | `Load_Done_rise='1'` $\to$ `"0101"` |
| `6` | `"0101"` | `S_CLR_ACC` | `PE_clr`, `Step_clr`, `Lane_clr`, `Flush_clr` | $\to$ `"0110"` |
| `7` | `"0110"` | `S_MAC_RUN` | `AGU_en`, `PE_en`, `Step_inc`, `Flush_clr` | `Mac_done='1'` $\to$ `"0111"` |
| `8` | `"0111"` | `S_MAC_FLUSH` | `PE_en`, `Flush_inc` (`AGU_en:='0'`, xả ống 2 nhịp) | `Flush2_done='1'` $\to$ `"1000"` |
| `9` | `"1000"` | `S_POST_RUN` | `Post_en`, `Pipe_en`, `Lane_inc`, `Flush_clr` | `Post_done='1'` $\to$ `"1001"` |
| `10` | `"1001"` | `S_POST_FLUSH` | `Pipe_en`, `Flush_inc` (`Post_en:='0'`, xả ống 3 nhịp) | `Flush3_done='1'` $\to$ `"1010"` |
| `11` | `"1010"` | `S_WRITE_OUT` | `Out_we`, `Coord_inc`, `Skip_we:=save_skip`, `Emb_we:=is_L18` | $\to$ `"1011"` |
| `12` | `"1011"` | `S_CHK_LAYER` | Kiểm tra `Layer_done` | `Layer_done='1'` $\to$ `"1100"`; `'0'` $\to$ `"0101"` |
| `13` | `"1100"` | `S_SWAP_BANK` | `Bank_tgl` | $\to$ `"1101"` |
| `14` | `"1101"` | `S_CHK_ALL` | Nếu `All_done='0'`: bật `Layer_inc` | `All_done='1'` $\to$ `"1110"`; `'0'` $\to$ `"0011"` |
| `15` | `"1110"` | `S_DONE` | `Done_o` (báo sẵn sàng đọc 16 từ 64-bit `Emb_o`) | $\to$ `"1111"` |
| `16` | `"1111"` | `S_WAIT_DROP` | `Done_o` (giữ cờ xong) | `Start_sync='0'` $\to$ `"0000"` |

### 6 cờ trạng thái (`Status Signals`: Datapath $\to$ Controller)
`Mac_done` (`step == mac_steps - 1`), `Flush2_done` (`flush == 1`), `Post_done` (`lane == 7`), `Flush3_done` (`flush == 2`), `Layer_done` (`(oh,ow,ocg) == max`), `All_done` (`Layer_idx == 17`).

---

## 6. Bảng cấu hình `Layer_Config_ROM` 18 tầng (khớp 100% `hardware_export_s2d/quant_params.json`)

| `idx` | Tên tầng (`quant_params.json`) | `pe_mode` | Vào `(C×H×W)` | Ra `(C×H×W)` | `S / P` | `mac_steps` (`8 PE`) | Weight (B) | PReLU | Skip / Res |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `0` | `L01_stem` | `'0'` (Std 3×3) | `12×32×32` (pad 16) | `32×16×16` | `2 / 1` | `108` | `3,456` | 1 | — |
| `1` | `L02_dw_stem_dw` | `'1'` (DW 3×3) | `32×16×16` | `32×16×16` | `1 / 1` | `9` | `288` | 1 | — |
| `2` | `L03_dw_stem_pw` | `'0'` (PW 1×1) | `32×16×16` | `32×16×16` | `1 / 0` | `32` | `1,024` | 0 | — |
| `3` | `L04_s1_exp` | `'0'` (PW 1×1) | `32×16×16` | `64×16×16` | `1 / 0` | `32` | `2,048` | 1 | — |
| `4` | `L05_s1_dw` | `'1'` (DW 3×3) | `64×16×16` | `64×8×8` | `2 / 1` | `9` | `576` | 1 | — |
| `5` | `L06_s1_pw` | `'0'` (PW 1×1) | `64×8×8` | `64×8×8` | `1 / 0` | `64` | `4,096` | 0 | **Save Skip** |
| `6` | `L07_s2_exp` | `'0'` (PW 1×1) | `64×8×8` | `128×8×8` | `1 / 0` | `64` | `8,192` | 1 | — |
| `7` | `L08_s2_dw` | `'1'` (DW 3×3) | `128×8×8` | `128×8×8` | `1 / 1` | `9` | `1,152` | 1 | — |
| `8` | `L09_s2_pw` | `'0'` (PW 1×1) | `128×8×8` | `64×8×8` | `1 / 0` | `128` | `8,192` | 0 | **Res2 Add** |
| `9` | `L10_s3_exp` | `'0'` (PW 1×1) | `64×8×8` | `256×8×8` | `1 / 0` | `64` | `16,384` | 1 | — |
| `10` | `L11_s3_dw` | `'1'` (DW 3×3) | `256×8×8` | `256×4×4` | `2 / 1` | `9` | `2,304` | 1 | — |
| `11` | `L12_s3_pw` | `'0'` (PW 1×1) | `256×4×4` | `128×4×4` | `1 / 0` | `256` | `32,768` | 0 | **Save Skip** |
| `12` | `L13_s4_exp` | `'0'` (PW 1×1) | `128×4×4` | `256×4×4` | `1 / 0` | `128` | `32,768` | 1 | — |
| `13` | `L14_s4_dw` | `'1'` (DW 3×3) | `256×4×4` | `256×4×4` | `1 / 1` | `9` | `2,304` | 1 | — |
| `14` | `L15_s4_pw` | `'0'` (PW 1×1) | `256×4×4` | `128×4×4` | `1 / 0` | `256` | `32,768` | 0 | **Res4 Add** |
| `15` | `L16_conv_sep` | `'0'` (PW 1×1) | `128×4×4` | `256×4×4` | `1 / 0` | `128` | `32,768` | 1 | — |
| `16` | `L17_gdconv` | `'1'` (GDW 4×4) | `256×4×4` | `256×1×1` | `1 / 0` | `16` | `4,096` | 0 | — |
| `17` | `L18_linear_conv` | `'0'` (PW 1×1) | `256×1×1` | `128×1×1` | `1 / 0` | `256` | `32,768` | 0 | **Emb 128-D** |

> **Kiểm chứng tổng số chu kỳ lõi @ 100 MHz:** `802,816` chu kỳ MAC thuần (`OC_PAR=8`) + `13,360` nhóm tọa độ × `16` chu kỳ điều khiển/hậu xử lý (`213,760`) + `76` chu kỳ chuyển tầng = **`1,016,652` chu kỳ ≈ `10.17 ms` (`~98.4 FPS` compute-only)**.

---

## 7. Cấu trúc triển khai RTL (VHDL-2008 trên AMD Vivado)

1. **`Datapath` (9 khối):** `Ping-Pong BRAM (8 RAMB36E1)` + `Weight Buffer (8 RAMB36E1)` + `Param Buffer (1 RAMB36E1)` + `Skip BRAM (1 RAMB36E1)` + `Data Router & Pipe_Delay_Reg` + `PE_Array_8DSP (8 DSP48E1)` + `Post_Proc_2DSP (2 DSP48E1 + 40 LUT)` + `AGU & Layer_Config_ROM (18×64b)` + `Out_Pack_Reg & Emb_Out_Buf (128 B)`.
2. **`FSM Controller` (Khối 10):** `tmfn_controller.vhd` (2-FF CDC Synchronizers + cạnh lên `Load_Done_rise` + 16 trạng thái 4-bit đồng bộ `100 MHz`).
