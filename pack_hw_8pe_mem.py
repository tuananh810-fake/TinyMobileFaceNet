"""
pack_hw_8pe_mem.py — Đóng gói trọng số, tham số & Golden Vectors sang chuẩn RTL 8-PE (HWC-8 64-bit & Param 72-bit)
=================================================================================================================
Chuyển đổi dữ liệu xuất phẳng (8-bit/32-bit) trong `s2d_training_workspace/hardware_export_s2d/` sang định dạng
nạp từng tầng (Per-Layer Streaming Load) khớp 1-đối-1 với kiến trúc RTL:
  - Ping-Pong BRAM (Bank A/B): HWC-8 64-bit (8 kênh INT8/từ; L01 input đệm 12 -> 16 kênh = 2048 từ = 16 KB)
  - Weight Buffer (Per-Layer): 64-bit/từ (8 kênh ra song song cho PE_Array_8DSP, tối đa 4096 từ = 32 KB)
  - Param Buffer  (Per-Layer): 72-bit/từ ([71:40]=Bias32 | [39:8]=M32 | [7:0]=Alpha_Q0.7)
  - Golden Vectors HWC-8     : 64-bit/từ cho toàn bộ 18 tầng + 2 nhánh Residual để đối chiếu trực tiếp trên Testbench VHDL.

Sau khi đóng gói, script tự động chạy bộ mô phỏng Bit-Exact của kiến trúc 8-PE (đọc thuần các file packed 64b/72b)
để xác nhận 0/128 byte sai lệch ở tầng cuối và 0 byte sai lệch trên toàn bộ 20 tensor kiểm chứng.
"""

import json
import os
import numpy as np


def read_mem_signed(path: str, bits: int) -> np.ndarray:
    vals = []
    mask = 1 << bits
    sign_bit = 1 << (bits - 1)
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            v = int(s, 16)
            if v >= sign_bit:
                v -= mask
            vals.append(v)
    dtype = np.int8 if bits == 8 else np.int32
    return np.array(vals, dtype=dtype)


def pack_8bytes_to_hex64(arr8: np.ndarray) -> str:
    """Đóng gói 8 byte INT8 có dấu thành 1 từ 64-bit (lane 0 ở byte thấp [7:0], lane 7 ở byte cao [63:56])."""
    word = 0
    for k in range(8):
        b = int(arr8[k]) & 0xFF
        word |= b << (8 * k)
    return f"{word:016x}"


def pack_param_to_hex72(bias_i32: int, m_i32: int, alpha_i8: int) -> str:
    """Đóng gói 1 từ 72-bit: [71:40]=Bias(32b) | [39:8]=M(32b) | [7:0]=Alpha(8b)."""
    word = ((int(bias_i32) & 0xFFFFFFFF) << 40) | ((int(m_i32) & 0xFFFFFFFF) << 8) | (int(alpha_i8) & 0xFF)
    return f"{word:018x}"


def pack_chw_to_hwc8_lines(tensor_chw: np.ndarray, pad_c_to: int = None) -> list:
    """Chuyển tensor INT8 (C, H, W) sang danh sách dòng hex 64-bit theo thứ tự địa chỉ ((h*W + w)*(C_pad/8) + cg)."""
    c, h, w = tensor_chw.shape
    c_pad = pad_c_to if pad_c_to is not None else c
    assert c_pad % 8 == 0 and c_pad >= c
    padded = np.zeros((c_pad, h, w), dtype=np.int8)
    padded[:c, :, :] = tensor_chw
    cg_cnt = c_pad // 8
    lines = []
    for ih in range(h):
        for iw in range(w):
            for cg in range(cg_cnt):
                lanes = padded[cg * 8 : (cg + 1) * 8, ih, iw]
                lines.append(pack_8bytes_to_hex64(lanes))
    return lines


def sym_round_shift(val: int, shift: int) -> int:
    """Làm tròn đối xứng khỏi 0 — khớp 100% train_qat_int8.py (dòng 335 & 349) và hàm VHDL sym_round_shift."""
    half = 1 << (shift - 1)
    if val >= 0:
        return (val + half) >> shift
    return -(((-val) + half) >> shift)


def clamp127(val: int) -> int:
    if val > 127:
        return 127
    if val < -127:
        return -127
    return val


def read_hex64_words(path: str) -> np.ndarray:
    words = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s:
                words.append(int(s, 16))
    return words


def unpack_word64_int8(word: int) -> list:
    out = []
    for k in range(8):
        v = (word >> (8 * k)) & 0xFF
        if v >= 128:
            v -= 256
        out.append(v)
    return out


def unpack_word72_param(word: int):
    alpha = word & 0xFF
    if alpha >= 128:
        alpha -= 256
    m = (word >> 8) & 0xFFFFFFFF
    if m >= (1 << 31):
        m -= (1 << 32)
    b = (word >> 40) & 0xFFFFFFFF
    if b >= (1 << 31):
        b -= (1 << 32)
    return b, m, alpha


def main():
    repo_root = os.path.dirname(os.path.abspath(__file__))
    src_dir = os.path.join(repo_root, "s2d_training_workspace", "hardware_export_s2d")
    gv_dir = os.path.join(src_dir, "golden_vectors")
    out_dir = os.path.join(src_dir, "packed_8pe")
    os.makedirs(out_dir, exist_ok=True)

    with open(os.path.join(src_dir, "quant_params.json"), "r", encoding="utf-8") as f:
        qp = json.load(f)

    all_w = read_mem_signed(os.path.join(src_dir, "weights_int8.mem"), 8)
    all_b = read_mem_signed(os.path.join(src_dir, "bias_int32.mem"), 32)
    all_m = read_mem_signed(os.path.join(src_dir, "requant_mult_int32.mem"), 32)
    all_p = read_mem_signed(os.path.join(src_dir, "prelu_q07.mem"), 8)

    # 1. Đóng gói ảnh đầu vào 32x32x12 -> đệm 16 kênh (2048 từ 64-bit = 16 KB)
    inp_flat = read_mem_signed(os.path.join(gv_dir, "input_32x32x12_int8.mem"), 8)
    inp_chw = inp_flat.reshape(12, 32, 32)
    inp_lines = pack_chw_to_hwc8_lines(inp_chw, pad_c_to=16)
    with open(os.path.join(out_dir, "input_hwc8_64b.mem"), "w", encoding="utf-8") as f:
        f.write("\n".join(inp_lines) + "\n")

    # 2. Đóng gói trọng số 64-bit, tham số 72-bit & golden vector 64-bit cho từng tầng L01..L18
    h_in, w_in = 32, 32
    layer_shapes = []
    manifest = {"input_words_64b": len(inp_lines), "layers": []}

    for idx, L in enumerate(qp["layers"]):
        name = L["name"]
        tag = f"L{idx+1:02d}"
        cin, cout = L["in_channels"], L["out_channels"]
        kh, kw = L["kernel_size"]
        sh, sw = L["stride"]
        ph, pw = L["padding"]
        g = L["groups"]
        pe_mode = 1 if g == cin and cin > 1 else 0  # '0': Std/PW, '1': DW/GDW
        ho = (h_in + 2 * ph - kh) // sh + 1
        wo = (w_in + 2 * pw - kw) // sw + 1

        # Trọng số: PyTorch OIHW = (cout, cin // g, kh, kw)
        w_slice = all_w[L["weight_offset"] : L["weight_offset"] + L["weight_count"]]
        w_tensor = w_slice.reshape(cout, cin // g, kh, kw)
        ocg_cnt = cout // 8

        w_lines = []
        for ocg in range(ocg_cnt):
            for ikh in range(kh):
                for ikw in range(kw):
                    if pe_mode == 0:
                        for ic in range(cin):
                            lanes = w_tensor[ocg * 8 : (ocg + 1) * 8, ic, ikh, ikw]
                            w_lines.append(pack_8bytes_to_hex64(lanes))
                    else:
                        lanes = w_tensor[ocg * 8 : (ocg + 1) * 8, 0, ikh, ikw]
                        w_lines.append(pack_8bytes_to_hex64(lanes))

        w_path = os.path.join(out_dir, f"{tag}_wgt_64b.mem")
        with open(w_path, "w", encoding="utf-8") as f:
            f.write("\n".join(w_lines) + "\n")

        # Tham số 72-bit: [71:40]=Bias | [39:8]=M | [7:0]=Alpha
        b_slice = all_b[L["bias_offset"] : L["bias_offset"] + L["bias_count"]]
        m_slice = all_m[L["mult_offset"] : L["mult_offset"] + L["mult_count"]]
        if L["has_prelu"]:
            p_slice = all_p[L["prelu_offset"] : L["prelu_offset"] + L["prelu_count"]]
        else:
            p_slice = np.zeros(cout, dtype=np.int8)

        prm_lines = [pack_param_to_hex72(b_slice[oc], m_slice[oc], p_slice[oc]) for oc in range(cout)]
        prm_path = os.path.join(out_dir, f"{tag}_prm_72b.mem")
        with open(prm_path, "w", encoding="utf-8") as f:
            f.write("\n".join(prm_lines) + "\n")

        # Golden vector đầu ra (sau Residual ở L09 và L15 dùng RES_stage2 / RES_stage4!)
        if idx == 8:
            gv_src = os.path.join(gv_dir, "RES_stage2_out_int8.mem")
        elif idx == 14:
            gv_src = os.path.join(gv_dir, "RES_stage4_out_int8.mem")
        else:
            gv_src = os.path.join(gv_dir, f"{name}_int8.mem")
        gv_chw = read_mem_signed(gv_src, 8).reshape(cout, ho, wo)
        gv_lines = pack_chw_to_hwc8_lines(gv_chw)
        gv_path = os.path.join(out_dir, f"{tag}_golden_64b.mem")
        with open(gv_path, "w", encoding="utf-8") as f:
            f.write("\n".join(gv_lines) + "\n")

        layer_shapes.append((idx, tag, name, cin, cout, h_in, w_in, ho, wo, kh, kw, sh, ph, pe_mode, L["has_prelu"]))
        manifest["layers"].append({
            "idx": idx,
            "tag": tag,
            "name": name,
            "wgt_words_64b": len(w_lines),
            "prm_words_72b": len(prm_lines),
            "out_words_64b": len(gv_lines),
        })
        h_in, w_in = ho, wo

    with open(os.path.join(out_dir, "packed_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print(f"[+] Đã đóng gói thành công 18 tầng 8-PE HWC-8 vào: {out_dir}")

    # 3. TỰ KIỂM CHỨNG BIT-EXACT: Chạy mô phỏng chính xác phần cứng 8-PE từ các file packed 64b/72b
    print("[*] Đang chạy mô phỏng kiểm chứng Bit-Exact Datapath 8-PE trên toàn bộ 18 tầng...")
    bank = [read_hex64_words(os.path.join(out_dir, "input_hwc8_64b.mem")), [0] * 2048]
    skip_ram = [0] * 512
    bank_sel = 0
    res2 = qp["residual_stage2"]
    res4 = qp["residual_stage4"]

    total_mismatches = 0
    for (idx, tag, name, cin, cout, hi, wi, ho, wo, kh, kw, st, pd, pe_mode, has_prelu) in layer_shapes:
        wgt_buf = read_hex64_words(os.path.join(out_dir, f"{tag}_wgt_64b.mem"))
        prm_buf = [int(l.strip(), 16) for l in open(os.path.join(out_dir, f"{tag}_prm_72b.mem"), encoding="utf-8") if l.strip()]
        golden_words = read_hex64_words(os.path.join(out_dir, f"{tag}_golden_64b.mem"))

        cin_pad = 16 if idx == 0 else cin
        shW_in = (wi).bit_length() - 1
        shC_in = (cin_pad // 8).bit_length() - 1
        shW_out = (wo).bit_length() - 1
        shC_out = (cout // 8).bit_length() - 1
        ocg_cnt = cout // 8
        save_skip = idx in (5, 11)
        has_res = idx in (8, 14)
        res_cfg = res2 if idx == 8 else res4

        out_bank = [0] * 2048
        for oh in range(ho):
            for ow in range(wo):
                w_addr = 0  # Reset w_addr đầu mỗi pixel không gian (0 bộ nhân!)
                for ocg in range(ocg_cnt):
                    preg = [0] * 8
                    for ikh in range(kh):
                        for ikw in range(kw):
                            ih = oh * st + ikh - pd
                            iw = ow * st + ikw - pd
                            is_pad = (ih < 0) or (ih >= hi) or (iw < 0) or (iw >= wi)
                            if pe_mode == 0:
                                for ic in range(cin):
                                    if is_pad:
                                        a_vec = [0] * 8
                                    else:
                                        icg = ic >> 3
                                        sub_ic = ic & 7
                                        act_addr = (((ih << shW_in) + iw) << shC_in) + icg
                                        act_bytes = unpack_word64_int8(bank[bank_sel][act_addr])
                                        a_vec = [act_bytes[sub_ic]] * 8
                                    w_vec = unpack_word64_int8(wgt_buf[w_addr])
                                    w_addr += 1
                                    for k in range(8):
                                        preg[k] += a_vec[k] * w_vec[k]
                            else:
                                if is_pad:
                                    a_vec = [0] * 8
                                else:
                                    act_addr = (((ih << shW_in) + iw) << shC_in) + ocg
                                    a_vec = unpack_word64_int8(bank[bank_sel][act_addr])
                                w_vec = unpack_word64_int8(wgt_buf[w_addr])
                                w_addr += 1
                                for k in range(8):
                                    preg[k] += a_vec[k] * w_vec[k]

                    # Post_Proc_2DSP cho 8 lanes
                    out_addr = (((oh << shW_out) + ow) << shC_out) + ocg
                    skip_bytes = unpack_word64_int8(skip_ram[out_addr]) if has_res else [0] * 8
                    pack = [0] * 8
                    for lane in range(8):
                        oc = (ocg << 3) + lane
                        bias_i, m_i, alpha_i = unpack_word72_param(prm_buf[oc])
                        acc_b = preg[lane] + bias_i
                        y_req = sym_round_shift(acc_b * m_i, 16)
                        if has_prelu:
                            y_act = (y_req * alpha_i) >> 7 if y_req < 0 else y_req
                            q_out = clamp127(y_act)
                        elif has_res:
                            x_br = clamp127(y_req)
                            res_acc = skip_bytes[lane] * res_cfg["m_skip"] + x_br * res_cfg["m_branch"]
                            q_out = clamp127(sym_round_shift(res_acc, res_cfg["shift"]))
                        else:
                            q_out = clamp127(y_req)
                        pack[lane] = q_out

                    packed_w = int(pack_8bytes_to_hex64(np.array(pack, dtype=np.int8)), 16)
                    out_bank[out_addr] = packed_w
                    if save_skip:
                        skip_ram[out_addr] = packed_w

        # So sánh từng từ 64-bit với Golden Vector
        layer_err = 0
        for a, gw in enumerate(golden_words):
            if out_bank[a] != gw:
                layer_err += 1
        total_mismatches += layer_err
        status = "PASS (0 err)" if layer_err == 0 else f"FAIL ({layer_err} words)"
        print(f"  {tag} {name:16s} | words={len(golden_words):4d} | wgt={len(wgt_buf):4d} | {status}")

        bank[1 - bank_sel] = out_bank
        bank_sel = 1 - bank_sel

    # Kiểm chứng 128 byte embedding cuối so với final_embedding_128d_int8.txt
    final_txt = np.loadtxt(os.path.join(gv_dir, "final_embedding_128d_int8.txt"), dtype=np.int32).reshape(-1)
    emb_out = []
    for a in range(16):
        emb_out.extend(unpack_word64_int8(bank[bank_sel][a]))
    emb_mismatch = int(np.sum(np.array(emb_out) != final_txt))
    print(f"\n=== KẾT QUẢ KIỂM CHỨNG BIT-EXACT 8-PE ===")
    print(f"  Tổng sai lệch 18 tầng : {total_mismatches} từ 64-bit")
    print(f"  Embedding 128-D cuối  : {128 - emb_mismatch}/128 bytes khớp tuyệt đối")
    assert total_mismatches == 0 and emb_mismatch == 0, "Bit-exact check FAILED!"
    print("  [OK] KHỚP 100.00% TỪNG BIT TRÊN TOÀN BỘ 18 TẦNG & 2 NHÁNH RESIDUAL!")


if __name__ == "__main__":
    main()
