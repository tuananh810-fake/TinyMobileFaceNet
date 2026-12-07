# Cẩm Nang Giải Mã CNN & Computational Graph Cho Người Mới Bắt Đầu
**Dự án:** TinyMobileFaceNet-32 (Nhận diện khuôn mặt trên FPGA Spartan-7)  
**Tác giả tổng hợp:** Nguyễn Sỹ Tuấn Anh  

---

## Mạch Tư Duy Logic (Đọc Từ Gốc Đến Ngọn)
Để không bị "ngợp" khi nhìn một bức ảnh Computational Graph dài hàng chục khối, ta không bao giờ đọc từ từng ô lẻ. Hãy đi theo đúng **4 bước tư duy** sau:

1. **Hiểu 4 "núm vặn" cơ bản của 1 lớp Convolution** (`kernel`, `stride`, `padding`, `groups`).
2. **Hiểu 2 công thức tính toán bắt buộc** (Output Shape, Parameters & MACs).
3. **Nhận diện 3 "mẫu lắp ghép" (Building Blocks)** tạo nên cả mạng.
4. **Đọc bản đồ tổng thể (Computational Graph)** từ trên xuống dưới như đọc sơ đồ một dây chuyền nhà máy.

---

## Phần 1: Giải Mã 4 Tham Số Cốt Lõi Của Mạng CNN

Hãy tưởng tượng một lớp **Convolution (tích chập)** giống như việc bạn cầm một **cái kính lúp (hoặc khung cửa sổ)** trượt qua một bức ảnh để tìm các đặc trưng (viền mắt, sống mũi, góc miệng...).

### 1. Kernel Size ($K$) — Kích thước "kính lúp"
* **Bản chất:** Kích thước của ma trận trọng số trượt trên ảnh (ví dụ: $3\times 3$, $1\times 1$, $4\times 4$).
* **Tác dụng:**
  * **$K = 3\times 3$:** Nhìn một vùng $3\times 3$ điểm ảnh xung quanh để bắt đặc trưng không gian (cạnh, góc, kết cấu da). Đây là kích thước tiêu chuẩn vàng trong CNN vì đủ nhỏ để nhẹ phần cứng nhưng đủ rộng để thấy hình khối.
  * **$K = 1\times 1$ (Pointwise Conv):** Không nhìn sang hàng xóm! Chỉ đứng tại đúng 1 tọa độ $(x, y)$ để **trộn thông tin giữa các kênh (channels)**, dùng để tăng số kênh (mở rộng) hoặc giảm số kênh (nén).
  * **$K = 4\times 4$ (chỉ dùng ở `gdconv` cuối mạng):** Lúc này ảnh đã thu nhỏ còn $4\times 4$, dùng kính lúp đúng bằng kích thước ảnh $4\times 4$ để gom toàn bộ khuôn mặt thành đúng $1\times 1$ điểm đại diện.

### 2. Stride ($S$) — "Bước nhảy" khi trượt kính lúp
* **Bản chất:** Mỗi lần dịch chuyển kính lúp sang phải hoặc xuống dưới, ta nhảy bao nhiêu pixel?
* **Tác dụng:**
  * **$S = 1$:** Nhích từng 1 pixel một $\rightarrow$ Kích thước ảnh đầu ra **giữ nguyên** (nếu có Padding phù hợp). Dùng để đào sâu đặc trưng tại chỗ.
  * **$S = 2$:** Nhảy cóc 2 pixel $\rightarrow$ Kích thước ảnh đầu ra **giảm đi một nửa** ($32 \rightarrow 16 \rightarrow 8 \rightarrow 4$). Đây là cách giảm độ phân giải thông minh vừa giúp giảm $4\times$ khối lượng tính toán, vừa giúp lớp sau có "tầm nhìn" bao quát cả khuôn mặt rộng hơn.

### 3. Padding ($P$) — "Viền đệm số 0" quanh ảnh
* **Bản chất:** Đắp thêm $P$ vòng số $0$ bao quanh viền ngoài của bức ảnh trước khi trượt kính lúp.
* **Vì sao cần?** Nếu dùng kính lúp $3\times 3$ mà không có viền ($P=0$), ảnh $32\times 32$ trượt xong sẽ bị teo thành $30\times 30$, mất dần thông tin ở mép ảnh.
* **Quy tắc vàng trong mô hình hiện tại:**
  * Với $K = 3$: luôn chọn **$P = 1$** $\rightarrow$ Nếu $S=1$, ảnh giữ nguyên kích thước; nếu $S=2$, ảnh giảm đúng một nửa.
  * Với $K = 1$ hoặc $K = 4$ (tại ảnh $4\times 4$): chọn **$P = 0$** vì kính lúp $1\times 1$ không bao giờ thò ra khỏi mép ảnh.

### 4. Groups ($G$) — "Chia tổ làm việc độc lập" (Chìa khóa giúp mạng siêu nhẹ!)
Đây là khái niệm quan trọng nhất tạo nên sự khác biệt giữa CNN cổ điển và MobileNet / TinyMobileFaceNet:
* **Conv thường ($G = 1$):** Mọi kênh đầu vào đều nhân chéo với mọi kênh đầu ra ("tất cả nói chuyện với tất cả"). Rất tốn phép nhân (MACs).
* **Depthwise Conv ($G = C_{in} = C_{out}$):** Chia thành $C_{in}$ tổ riêng biệt. **Kênh 1 chỉ nhân với bộ lọc 1, Kênh 2 chỉ nhân với bộ lọc 2...** Không trộn chéo giữa các kênh!
  * *Kết quả:* Giảm số phép tính và trọng số đi gần $C_{in}$ lần (ví dụ với 64 kênh, nhẹ đi tới ~64 lần!).
  * *Bù lại:* Sau khi lọc không gian độc lập xong, ta gắn ngay một lớp **Pointwise Conv ($K=1\times 1, G=1$)** để trộn thông tin giữa các kênh lại với nhau. Cặp đôi **Depthwise $3\times 3$ + Pointwise $1\times 1$** được gọi là *Depthwise Separable Convolution*.

---

## Phần 2: Hai Công Thức Tự Tính Bất Kỳ Layer Nào

Khi nhìn vào một lớp Convolution có:
- Đầu vào: $(H_{in}, W_{in}, C_{in})$
- Tham số: Kernel $K$, Stride $S$, Padding $P$, Groups $G$, Số kênh đầu ra $C_{out}$

### Công thức 1: Xác định kích thước đầu ra (Output Shape)
$$H_{out} = \left\lfloor \frac{H_{in} + 2P - K}{S} \right\rfloor + 1$$

*(Với ảnh vuông $H = W$ nên $W_{out} = H_{out}$)*

*Ví dụ kiểm chứng ở lớp `stem` đầu tiên:*
- Đầu vào: $32\times 32\times 3$. Tham số: $K=3, S=2, P=1, C_{out}=32$.
- $H_{out} = \lfloor (32 + 2\cdot 1 - 3) / 2 \rfloor + 1 = \lfloor 31 / 2 \rfloor + 1 = 15 + 1 = 16$.
- $\rightarrow$ Đầu ra là **$16\times 16\times 32$**.

### Công thức 2: Tính số Tham số (Weights) và số phép Nhân-Cộng (MACs)
- **Số trọng số (Weight Params):**
  $$\text{Weights} = K \times K \times \left(\frac{C_{in}}{G}\right) \times C_{out}$$
  *(Cộng thêm `Bias` = $C_{out}$ phần tử nếu lớp đó có bias)*
- **Số phép tính MACs (1 MAC = 1 phép nhân + 1 phép cộng):**
  $$\text{MACs} = H_{out} \times W_{out} \times \text{Weights}$$

*Ví dụ so sánh sức mạnh của `groups`:*
- Nếu lớp `stage3` DW Conv ($8\times 8\times 256 \rightarrow 4\times 4\times 256, K=3, S=2$) dùng Conv thường ($G=1$):
  $\text{Weights} = 3\times 3\times 256\times 256 = 589,824$ (quá nặng cho FPGA!).
- Nhờ dùng Depthwise ($G=256$):
  $\text{Weights} = 3\times 3\times (256/256)\times 256 = \mathbf{2,304}$ (giảm **256 lần**!).

---

## Phần 3: Giải Mã 3 "Mẫu Lắp Ghép" Trong TinyMobileFaceNet

Bức ảnh Computational Graph nhìn dài nhưng thực chất chỉ lặp đi lặp lại **3 mẫu thiết kế** sau:

### Mẫu 1: `ConvBlock` (Khối Conv chuẩn)
* **Cấu trúc trên Graph:** `_convolution` $\rightarrow$ `prelu`
  *(Lưu ý: Khi train có `BatchNorm2d` ở giữa, nhưng sau khi gọi `fold_bn()` để xuất phần cứng thì BatchNorm được gộp toán học thẳng vào `weight` và `bias` của `_convolution` nên biến mất khỏi graph suy diễn).*
* **Nhiệm vụ:** Trích xuất đặc trưng cơ bản và giữ độ phi tuyến (`PReLU`: nếu âm thì nhân với hệ số $\alpha$ nhỏ chứ không cắt về 0 như ReLU, giúp giữ chi tiết khuôn mặt tốt hơn).

### Mẫu 2: `Bottleneck` (Khối Cổ Chai Đảo Ngược - Inverted Residual)
Đây là xương sống của mạng (`stage1`, `stage2`, `stage3`, `stage4`), gồm **3 bước liên tiếp**:
1. **Expand (Mở rộng - Conv $1\times 1$ + PReLU):** Phình số kênh lên gấp $t$ lần (`expansion_factor` = 2 hoặc 4) để không gian biểu diễn rộng rãi trước khi lọc.
2. **Depthwise (Lọc không gian - DW Conv $3\times 3, G=C$ + PReLU):** Lọc chi tiết trên từng kênh độc lập (và thu nhỏ ảnh một nửa nếu $S=2$).
3. **Linear Pointwise (Nén tuyến tính - Conv $1\times 1$, KHÔNG có PReLU):** Nén số kênh về lại kích thước mục tiêu. *Lý do không dùng PReLU ở đây:* Khi ép thông tin về ít kênh hơn, hàm kích hoạt phi tuyến sẽ làm mất mát thông tin, nên giữ tuyến tính (Linear) để bảo toàn đặc trưng.
* **Cơ chế Residual (`add` - Đường tắt):** Nếu kích thước ảnh không đổi ($S=1$) và số kênh vào bằng số kênh ra ($C_{in} = C_{out}$), mạng sẽ vẽ một mũi tên vòng từ đầu khối nối thẳng vào nút **`add`** ở cuối khối (`stage2` và `stage4`). Nhờ đường tắt này, thông tin gốc không bị mai một qua các lớp sâu.

### Mẫu 3: Khối Đầu Ra (Head) — `GDConv` + `Linear` + `L2 Norm`
1. **`gdconv` ($K=4\times 4, G=256$):** Thay vì dùng *Global Average Pooling* (cộng trung bình đều mọi pixel như mạng phân loại ảnh thường), MobileFaceNet dùng **Global Depthwise Conv $4\times 4$**. Vì trên khuôn mặt, vùng mắt/mũi ở trung tâm quan trọng hơn vùng rìa tóc/tai, `gdconv` học riêng trọng số cho từng vị trí trong lưới $4\times 4$ để gom thành $1\times 1\times 256$.
2. **`linear_conv` ($K=1\times 1$):** Ép vector $256$ chiều thành vector đặc trưng khuôn mặt **$128$ chiều (Face Embedding)**.
3. **`L2 Normalization` (Cụm nút rối ở đáy Graph):**
   Trên graph xuất hiện các nút `size`, `MaxVn/view`, `int`, `slice`, `linalg_vector_norm`, `clamp_min`, `expand_as`, `div`.
   Đừng hoảng! Toàn bộ cụm 7 nút đó chỉ làm đúng **1 phép toán học duy nhất**:
   $$\hat{e} = \frac{e}{\max(\|e\|_2, \epsilon)}$$
   Tức là:
   - `view`: Duỗi tensor $[1, 128, 1, 1]$ thành vector 1 chiều $[1, 128]$.
   - `linalg_vector_norm`: Tính độ dài hình học của vector: $\|e\|_2 = \sqrt{\sum_{i=1}^{128} e_i^2}$.
   - `clamp_min`: Chống chia cho $0$ (kẹp mẫu số tối thiểu $\ge 10^{-12}$).
   - `expand_as` + `div`: Chia từng phần tử trong 128 số cho độ dài đó để chuẩn hóa vector về **độ dài đơn vị = 1** (nằm trên mặt cầu đơn vị). Khi đó, so sánh 2 khuôn mặt chỉ cần nhân vô hướng (Cosine Similarity).

---

## Phần 4: Vì Sao TinyMobileFaceNet-32 Chọn Bộ Tham Số Hiện Tại?

1. **Ảnh vào $32\times 32$ và thu nhỏ $32 \rightarrow 16 \rightarrow 8 \rightarrow 4$:**
   - Phù hợp tài nguyên FPGA **Spartan-7 XC7S25** (BRAM và DSP hạn chế): ảnh $32\times 32$ chỉ tốn vài KB RAM để lưu feature map thay vì hàng trăm KB như ảnh $112\times 112$.
   - Thu nhỏ dần qua 3 lần `stride=2` (`stem`, `stage1`, `stage3`) giúp tầng đầu nhìn chi tiết nhỏ (mí mắt, cánh mũi), tầng cuối $4\times 4$ nhìn trọn bố cục cả khuôn mặt trước khi `gdconv` gộp thành vector 128 chiều.
2. **Số kênh tăng dần $3 \rightarrow 32 \rightarrow 64 \rightarrow 128 \rightarrow 256$** *(bản v4 Space-to-Depth nâng đầu vào $12 \rightarrow 32 \rightarrow 64 \rightarrow 128 \rightarrow 256$, đệm 0 thành 16 kênh theo chuẩn bus `HWC-8` 64-bit)*:
   - Khi kích thước ảnh giảm đi $4\times$ về diện tích ($H\times W$), ta tăng số kênh lên $2\times$ để bù lại dung lượng chứa thông tin trừu tượng mà bộ nhớ BRAM vẫn giữ ở mức cực nhỏ ($\le 16\text{ KB}$ mỗi bank).
3. **Tổng hợp toàn bộ 18 lớp Conv:**
   - `stem` (1) + `dw_stem` (2) + `stage1` (3) + `stage2` (3) + `stage3` (3) + `stage4` (3) + `conv_sep` (1) + `gdconv` (1) + `linear_conv` (1) = **18 lớp Convolution**.
   - **Bản v4 Space-to-Depth (`32×32×12`, bản chốt hiện tại):** Tổng tham số sau gập BN là **222,208** (trọng số Conv `217,952 B = 212.84 KB` INT8, nạp từng tầng qua `Weight Buffer 32 KB`) và tổng phép tính **6.42 triệu MACs** — chạy thời gian thực **`10.17 ms` lõi (~98.4 FPS; `8.03 ms` MAC thuần)** trên kiến trúc **8 PE song song theo kênh ra + 2 DSP hậu xử lý (`10/80 DSP48E1`, `18.0/45 RAMB36E1`) @ 100 MHz**. *(Bản cơ sở v3 `32×32×3`: 219,616 tham số, `210.31 KB` trọng số, `5.76M MACs`, `9.34 ms` lõi trên cùng phần cứng 8 PE).*
