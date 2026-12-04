# -*- coding: utf-8 -*-
"""
HỆ THỐNG HUẤN LUYỆN ĐỘC LẬP: TINY-MOBILEFACENET SPACE-TO-DEPTH (64x64 -> 32x32x12)
Chạy SONG SONG cả 2 nhánh FP32 và QAT Full-INT8 vô tận cho đến khi nhấn Ctrl+C!

Tác giả: Nguyễn Sỹ Tuấn Anh
Lưu trữ hoàn toàn độc lập tại: TinyMobileFaceNet/s2d_training_workspace/
  - weights_fp32/         : best_s2d_fp32.pt, latest_s2d_fp32.pt
  - weights_int8/         : best_s2d_qat_int8.pt, latest_s2d_qat_int8.pt
  - hardware_export_s2d/  : weights_int8.mem, bias_int32.mem, requant_mult_int32.mem,
                            prelu_q07.mem, quant_params.json, golden_vectors/
  - history_s2d_fp32_int8.csv
  - s2d_fp32_vs_int8_curve.png

Tuyệt đối KHÔNG chạm vào weights/ hoặc hardware_export/ của bản 32x32x3 gốc!
"""

import os
import sys
import csv
import json
import time
import random
import datetime
import argparse
import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import roc_curve, auc

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)

from tiny_mobilefacenet import TinyMobileFaceNet32, ConvBlock
from train_lfw_distill import DistillationLoss, read_lfw_pairs
from train_qat_int8 import TinyMobileFaceNet32_QAT, IntegerOnlyGoldenModel, write_mem_hex


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def space_to_depth_2x(img_64):
    """Gập ảnh (64, 64, 3) thành (32, 32, 12) với 0 phép nhân (PixelUnshuffle r=2)."""
    return np.concatenate([
        img_64[0::2, 0::2, :],
        img_64[0::2, 1::2, :],
        img_64[1::2, 0::2, :],
        img_64[1::2, 1::2, :],
    ], axis=-1)


def build_s2d_fp32(embedding_size=128, use_bn=True):
    model = TinyMobileFaceNet32(embedding_size=embedding_size, use_bn=use_bn)
    model.stem = ConvBlock(in_c=12, out_c=32, kernel_size=3, stride=2, padding=1, use_bn=use_bn)
    return model


class S2DInRAMDataset(Dataset):
    """Preload 13,233 ảnh 112x112 vào RAM 1 lần để train song song siêu nhanh."""
    def __init__(self, aligned_dir, augment=True):
        self.image_paths = []
        for root, _, files in os.walk(aligned_dir):
            for f in sorted(files):
                if f.lower().endswith((".jpg", ".png", ".jpeg")):
                    self.image_paths.append(os.path.join(root, f))
        if not self.image_paths:
            raise RuntimeError(f"Không tìm thấy ảnh trong {aligned_dir}")
        self.augment = augment
        t0 = time.time()
        print(f"[+] Đang nạp {len(self.image_paths):,} ảnh 112x112 vào RAM...", flush=True)
        self.images = []
        for p in self.image_paths:
            img_bgr = cv2.imread(p)
            img_rgb = np.zeros((112, 112, 3), dtype=np.uint8) if img_bgr is None else cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            self.images.append(img_rgb)
        print(f"[+] Nạp RAM hoàn tất trong {time.time() - t0:.1f}s!", flush=True)

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_rgb = self.images[idx]
        if self.augment:
            if np.random.rand() > 0.5:
                img_rgb = cv2.flip(img_rgb, 1)
            if np.random.rand() > 0.4:
                angle = np.random.uniform(-8.0, 8.0)
                scale = np.random.uniform(0.94, 1.06)
                tx = np.random.uniform(-4.0, 4.0)
                ty = np.random.uniform(-4.0, 4.0)
                M = cv2.getRotationMatrix2D((56.0, 56.0), angle, scale)
                M[0, 2] += tx
                M[1, 2] += ty
                img_rgb = cv2.warpAffine(
                    img_rgb, M, (112, 112),
                    flags=cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_REFLECT_101,
                )
            alpha = np.random.uniform(0.85, 1.15)
            beta = np.random.randint(-15, 15)
            img_rgb = np.clip(img_rgb.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)

        interp = cv2.INTER_LINEAR if (self.augment and np.random.rand() < 0.25) else cv2.INTER_AREA
        img_64 = cv2.resize(img_rgb, (64, 64), interpolation=interp)
        img_s2d = space_to_depth_2x(img_64)

        t_student = (torch.from_numpy(img_s2d.transpose(2, 0, 1).copy()).float() - 127.5) / 128.0
        t_teacher = (torch.from_numpy(img_rgb.transpose(2, 0, 1).copy()).float() - 127.5) / 128.0
        return t_student, t_teacher


def prepare_eval_cache(pairs):
    """Đọc sẵn tất cả ảnh unique trong 6,000 cặp LFW để đánh giá chỉ mất ~1 giây/lần!"""
    unique_paths = sorted({p for fold in pairs for (f1, f2, _) in fold for p in (f1, f2)})
    t0 = time.time()
    print(f"[+] Đang cache {len(unique_paths):,} ảnh đánh giá LFW (64x64 -> S2D 32x32x12)...", flush=True)
    cache_t1, cache_t2 = [], []
    for path in unique_paths:
        img_bgr = cv2.imread(path)
        img_rgb = np.zeros((112, 112, 3), dtype=np.uint8) if img_bgr is None else cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        im64 = cv2.resize(img_rgb, (64, 64), interpolation=cv2.INTER_AREA)
        im64_f = cv2.flip(im64, 1)
        s1 = space_to_depth_2x(im64)
        s2 = space_to_depth_2x(im64_f)
        cache_t1.append((torch.from_numpy(s1.transpose(2, 0, 1).copy()).float() - 127.5) / 128.0)
        cache_t2.append((torch.from_numpy(s2.transpose(2, 0, 1).copy()).float() - 127.5) / 128.0)
    print(f"[+] Cache LFW xong trong {time.time() - t0:.1f}s!", flush=True)
    return unique_paths, torch.stack(cache_t1), torch.stack(cache_t2)


@torch.no_grad()
def evaluate_lfw_cached(forward_fn, pairs, unique_paths, tensor_orig, tensor_flip, device, batch_size=256):
    emb_map = {}
    n = len(unique_paths)
    for i in range(0, n, batch_size):
        x1 = tensor_orig[i:i + batch_size].to(device, non_blocking=True)
        x2 = tensor_flip[i:i + batch_size].to(device, non_blocking=True)
        v1 = forward_fn(x1)
        v2 = forward_fn(x2)
        v = F.normalize(v1 + v2, p=2, dim=1).cpu().numpy()
        for p, vec in zip(unique_paths[i:i + batch_size], v):
            emb_map[p] = vec

    fold_scores, fold_labels = [], []
    for fold in pairs:
        s_list, l_list = [], []
        for f1, f2, lbl in fold:
            s_list.append(float(np.dot(emb_map[f1], emb_map[f2])))
            l_list.append(lbl)
        fold_scores.append(np.array(s_list))
        fold_labels.append(np.array(l_list))

    accs = []
    thresholds = np.arange(-1.0, 1.0, 0.005)
    for val_idx in range(10):
        tr_s = np.concatenate([fold_scores[j] for j in range(10) if j != val_idx])
        tr_l = np.concatenate([fold_labels[j] for j in range(10) if j != val_idx])
        best_th, best_tr = 0.0, 0.0
        for th in thresholds:
            acc = np.mean((tr_s >= th) == tr_l)
            if acc > best_tr:
                best_tr, best_th = acc, th
        val_acc = np.mean((fold_scores[val_idx] >= best_th) == fold_labels[val_idx])
        accs.append(val_acc * 100.0)

    all_s = np.concatenate(fold_scores)
    all_l = np.concatenate(fold_labels)
    fpr, tpr, ths = roc_curve(all_l, all_s)
    roc_auc = auc(fpr, tpr)
    fnr = 1.0 - tpr
    eer_idx = np.nanargmin(np.abs(fnr - fpr))
    eer = (fpr[eer_idx] + fnr[eer_idx]) / 2.0 * 100.0
    best_th_all = float(ths[eer_idx])
    return float(np.mean(accs)), float(np.std(accs)), float(roc_auc), float(eer), best_th_all


def append_csv(csv_path, row):
    fields = [
        "Timestamp", "Epoch", "Elapsed_Mins",
        "Loss_FP32", "LFW_FP32", "Std_FP32", "AUC_FP32", "EER_FP32",
        "Loss_INT8", "LFW_INT8", "Std_INT8", "AUC_INT8", "EER_INT8",
        "Gap_INT8_vs_FP32"
    ]
    exists = os.path.exists(csv_path)
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        if not exists:
            w.writeheader()
        w.writerow(row)


def plot_progress_curve(csv_path, save_path):
    if not os.path.exists(csv_path):
        return
    epochs, acc_fp32, acc_int8, loss_fp32, loss_int8 = [], [], [], [], []
    with open(csv_path, "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            epochs.append(int(r["Epoch"]))
            acc_fp32.append(float(r["LFW_FP32"]))
            acc_int8.append(float(r["LFW_INT8"]) if r["LFW_INT8"] != "N/A" else np.nan)
            loss_fp32.append(float(r["Loss_FP32"]))
            loss_int8.append(float(r["Loss_INT8"]) if r["Loss_INT8"] != "N/A" else np.nan)
    if not epochs:
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    ax1.plot(epochs, acc_fp32, "o-", label="FP32 (S2D 32x32x12)", color="#1f77b4", linewidth=2)
    ax1.plot(epochs, acc_int8, "s-", label="QAT INT8 (S2D 32x32x12)", color="#d62728", linewidth=2)
    ax1.set_title("LFW 10-Fold Accuracy: FP32 vs QAT INT8 (Space-to-Depth)")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Accuracy (%)")
    ax1.grid(True, linestyle="--", alpha=0.5)
    ax1.legend()

    ax2.plot(epochs, loss_fp32, "o-", label="Distill Loss FP32", color="#1f77b4", linewidth=2)
    ax2.plot(epochs, loss_int8, "s-", label="Distill Loss QAT INT8", color="#d62728", linewidth=2)
    ax2.set_title("Distillation Loss (FP32 vs QAT INT8)")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Loss")
    ax2.grid(True, linestyle="--", alpha=0.5)
    ax2.legend()

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)


def export_s2d_hardware(qat_model, sample_img_path, export_dir, device, metrics):
    """Xuất gói phần cứng riêng cho Space-to-Depth INT8 (32x32x12) vào s2d_training_workspace/hardware_export_s2d/."""
    os.makedirs(export_dir, exist_ok=True)
    gv_dir = os.path.join(export_dir, "golden_vectors")
    os.makedirs(gv_dir, exist_ok=True)

    golden = IntegerOnlyGoldenModel(qat_model, device)
    all_w, all_b, all_m, all_p = [], [], [], []
    w_off = b_off = m_off = p_off = 0
    layer_meta = []

    for spec in golden.layer_specs:
        w_np = spec["w_int8"].cpu().numpy().reshape(-1)
        b_np = spec["b_int32"].cpu().numpy().reshape(-1)
        m_np = spec["m_int32"].cpu().numpy().reshape(-1)
        all_w.append(w_np)
        all_b.append(b_np)
        all_m.append(m_np)

        meta = {
            "name": spec["name"],
            "in_channels": spec["in_channels"],
            "out_channels": spec["out_channels"],
            "kernel_size": list(spec["kernel_size"]),
            "stride": list(spec["stride"]),
            "padding": list(spec["padding"]),
            "groups": spec["groups"],
            "shift": spec["shift"],
            "weight_offset": w_off,
            "weight_count": int(w_np.size),
            "bias_offset": b_off,
            "bias_count": int(b_np.size),
            "mult_offset": m_off,
            "mult_count": int(m_np.size),
            "has_prelu": spec["alpha_q07"] is not None,
        }
        w_off += int(w_np.size)
        b_off += int(b_np.size)
        m_off += int(m_np.size)

        if spec["alpha_q07"] is not None:
            p_np = spec["alpha_q07"].cpu().numpy().reshape(-1)
            all_p.append(p_np)
            meta["prelu_offset"] = p_off
            meta["prelu_count"] = int(p_np.size)
            p_off += int(p_np.size)
        layer_meta.append(meta)

    write_mem_hex(os.path.join(export_dir, "weights_int8.mem"), np.concatenate(all_w), 8)
    write_mem_hex(os.path.join(export_dir, "bias_int32.mem"), np.concatenate(all_b), 32)
    write_mem_hex(os.path.join(export_dir, "requant_mult_int32.mem"), np.concatenate(all_m), 32)
    write_mem_hex(os.path.join(export_dir, "prelu_q07.mem"), np.concatenate(all_p), 8)

    # Xuất Golden Vector mẫu cho input 32x32x12
    img_bgr = cv2.imread(sample_img_path)
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    img_64 = cv2.resize(img_rgb, (64, 64), interpolation=cv2.INTER_AREA)
    img_s2d = space_to_depth_2x(img_64)
    x_f = (torch.from_numpy(img_s2d.transpose(2, 0, 1).copy()).float() - 127.5) / 128.0
    x_int8 = torch.round(x_f * 127.0).clamp(-127, 127).to(torch.int8).unsqueeze(0).to(device)
    write_mem_hex(os.path.join(gv_dir, "input_32x32x12_int8.mem"), x_int8.cpu().numpy().reshape(-1), 8)

    emb_int8, traces = golden.forward_int8(x_int8, capture_layers=True)
    for tname, tval in traces.items():
        write_mem_hex(os.path.join(gv_dir, f"{tname}_int8.mem"), tval.cpu().numpy().reshape(-1), 8)
    np.savetxt(os.path.join(gv_dir, "final_embedding_128d_int8.txt"), emb_int8.cpu().numpy().reshape(-1), fmt="%d")

    quant_json = {
        "model": "TinyMobileFaceNet-32-SpaceToDepth (64x64 -> 32x32x12)",
        "author": "Nguyễn Sỹ Tuấn Anh",
        "input_shape": [1, 12, 32, 32],
        "input_bytes_int8": 12288,
        "total_weight_bytes": w_off,
        "total_bias_vals": b_off,
        "total_prelu_bytes": p_off,
        "residual_stage2": golden.res_s2,
        "residual_stage4": golden.res_s4,
        "metrics": metrics,
        "layers": layer_meta,
    }
    with open(os.path.join(export_dir, "quant_params.json"), "w", encoding="utf-8") as f:
        json.dump(quant_json, f, indent=2, ensure_ascii=False)
    print(f"[+] Đã xuất trọn gói phần cứng S2D INT8 tại: {export_dir}", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Train Song Song FP32 + QAT INT8 (Space-to-Depth) vô tận tới khi Ctrl+C")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr-fp32", type=float, default=1.5e-3)
    parser.add_argument("--lr-int8", type=float, default=3e-4)
    parser.add_argument("--warmup-fp32", type=int, default=15, help="Số epoch warm-up FP32 trước khi bật nhánh QAT INT8 song song")
    parser.add_argument("--eval-every", type=int, default=10, help="Đánh giá LFW 10-Fold mỗi N epochs")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dev_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"

    # Thư mục độc lập hoàn toàn
    ws_dir = os.path.join(SCRIPT_DIR, "s2d_training_workspace")
    w_fp32_dir = os.path.join(ws_dir, "weights_fp32")
    w_int8_dir = os.path.join(ws_dir, "weights_int8")
    hw_dir = os.path.join(ws_dir, "hardware_export_s2d")
    csv_path = os.path.join(ws_dir, "history_s2d_fp32_int8.csv")
    curve_path = os.path.join(ws_dir, "s2d_fp32_vs_int8_curve.png")
    state_meta_path = os.path.join(ws_dir, "train_state.json")
    for d in (ws_dir, w_fp32_dir, w_int8_dir, hw_dir):
        os.makedirs(d, exist_ok=True)

    data_root = os.path.normpath(os.path.join(SCRIPT_DIR, "..", "Python", "lfw_dataset"))
    aligned_dir = os.path.join(data_root, "lfw_aligned_retina_112")
    pairs_path = os.path.join(data_root, "pairs.txt")
    teacher_path = os.path.normpath(os.path.join(SCRIPT_DIR, "..", "Python", "mobilefacenet_scripted.pt"))

    print("=" * 78)
    print("TRAINING ĐỘC LẬP SPACE-TO-DEPTH (64x64 -> 32x32x12): SONG SONG FP32 + QAT INT8")
    print(f"- Thiết bị      : {device} ({dev_name})")
    print(f"- Thư mục lưu   : {ws_dir}")
    print(f"- Chế độ        : CHẠY VÔ TẬN — Nhấn [Ctrl + C] bất cứ lúc nào để dừng an toàn!")
    print("=" * 78, flush=True)

    teacher = torch.jit.load(teacher_path, map_location=device)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad = False

    dataset = S2DInRAMDataset(aligned_dir, augment=True)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=0, pin_memory=True, drop_last=True)
    pairs = read_lfw_pairs(pairs_path, aligned_dir)
    unique_paths, eval_t1, eval_t2 = prepare_eval_cache(pairs)

    model_fp32 = build_s2d_fp32(embedding_size=128, use_bn=True).to(device)
    model_int8 = None
    opt_fp32 = torch.optim.AdamW(model_fp32.parameters(), lr=args.lr_fp32, weight_decay=1e-4)
    opt_int8 = None
    criterion = DistillationLoss(rel_weight=5.0)

    start_epoch = 0
    best_acc_fp32 = 0.0
    best_acc_int8 = 0.0
    int8_active = False

    # Tự động Resume nếu đã có checkpoint trong s2d_training_workspace
    latest_fp32_p = os.path.join(w_fp32_dir, "latest_s2d_fp32.pt")
    latest_int8_p = os.path.join(w_int8_dir, "latest_s2d_qat_int8.pt")
    if os.path.exists(state_meta_path) and os.path.exists(latest_fp32_p):
        with open(state_meta_path, "r", encoding="utf-8") as f:
            st = json.load(f)
        start_epoch = st.get("epoch", 0)
        best_acc_fp32 = st.get("best_acc_fp32", 0.0)
        best_acc_int8 = st.get("best_acc_int8", 0.0)
        model_fp32.load_state_dict(torch.load(latest_fp32_p, map_location=device))
        print(f"[+] RESUME FP32 từ Epoch {start_epoch} (Best FP32: {best_acc_fp32:.2f}%)", flush=True)
        if os.path.exists(latest_int8_p):
            model_int8 = TinyMobileFaceNet32_QAT(model_fp32.fold_bn()).to(device)
            model_int8.load_state_dict(torch.load(latest_int8_p, map_location=device))
            opt_int8 = torch.optim.AdamW(model_int8.parameters(), lr=args.lr_int8, weight_decay=1e-5)
            int8_active = True
            print(f"[+] RESUME QAT INT8 từ Epoch {start_epoch} (Best INT8: {best_acc_int8:.2f}%)", flush=True)

    def activate_int8_branch():
        nonlocal model_int8, opt_int8, int8_active
        print("\n[*] Kích hoạt nhánh QAT Full-INT8 song song (BN Folding + Calibration)...", flush=True)
        folded = model_fp32.fold_bn().to(device)
        model_int8 = TinyMobileFaceNet32_QAT(folded).to(device)
        model_int8.eval()
        model_int8.set_calibrating(True)
        with torch.no_grad():
            for bi, (x_s, _) in enumerate(loader):
                model_int8(x_s.to(device), enable_quant=False)
                if bi >= 25:
                    break
        model_int8.finalize_calibration()
        opt_int8 = torch.optim.AdamW(model_int8.parameters(), lr=args.lr_int8, weight_decay=1e-5)
        int8_active = True
        print("[+] Nhánh QAT Full-INT8 đã sẵn sàng chạy song song với FP32!\n", flush=True)

    t_start = time.time()
    epoch = start_epoch

    def save_state():
        torch.save(model_fp32.state_dict(), latest_fp32_p)
        if int8_active and model_int8 is not None:
            torch.save(model_int8.state_dict(), latest_int8_p)
        with open(state_meta_path, "w", encoding="utf-8") as f:
            json.dump({
                "epoch": epoch,
                "best_acc_fp32": best_acc_fp32,
                "best_acc_int8": best_acc_int8,
                "int8_active": int8_active,
                "updated_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            }, f, indent=2)

    try:
        while True:
            epoch += 1
            if not int8_active and epoch > args.warmup_fp32:
                activate_int8_branch()

            model_fp32.train()
            if int8_active:
                model_int8.train()

            loss_f_sum = 0.0
            loss_q_sum = 0.0
            n_batches = 0

            for x_s, x_t in loader:
                x_s = x_s.to(device, non_blocking=True)
                x_t = x_t.to(device, non_blocking=True)
                with torch.no_grad():
                    z_t = F.normalize(teacher(x_t), p=2, dim=1)

                # 1. Cập nhật nhánh FP32
                opt_fp32.zero_grad()
                lf, _, _ = criterion(model_fp32(x_s), z_t)
                lf.backward()
                opt_fp32.step()
                loss_f_sum += lf.item()

                # 2. Cập nhật song song nhánh QAT INT8 (khi đã qua warm-up)
                if int8_active:
                    opt_int8.zero_grad()
                    lq, _, _ = criterion(model_int8(x_s, enable_quant=True), z_t)
                    lq.backward()
                    opt_int8.step()
                    loss_q_sum += lq.item()

                n_batches += 1

            avg_lf = loss_f_sum / n_batches
            avg_lq = (loss_q_sum / n_batches) if int8_active else None
            mins = (time.time() - t_start) / 60.0

            if int8_active:
                print(f"Epoch {epoch:4d} ({mins:5.1f}m) | Loss FP32: {avg_lf:.5f} | Loss INT8: {avg_lq:.5f}", flush=True)
            else:
                print(f"Epoch {epoch:4d} ({mins:5.1f}m) | [Warm-up FP32 {epoch}/{args.warmup_fp32}] Loss FP32: {avg_lf:.5f}", flush=True)

            if epoch % args.eval_every == 0:
                model_fp32.eval()
                acc_f, std_f, auc_f, eer_f, _ = evaluate_lfw_cached(
                    lambda x: model_fp32(x), pairs, unique_paths, eval_t1, eval_t2, device
                )
                msg = f"  >> [EVAL Ep {epoch:4d}] FP32: {acc_f:.2f}% ± {std_f:.2f}% (AUC {auc_f:.4f}, EER {eer_f:.2f}%)"
                if acc_f > best_acc_fp32:
                    best_acc_fp32 = acc_f
                    torch.save(model_fp32.state_dict(), os.path.join(w_fp32_dir, "best_s2d_fp32.pt"))
                    msg += " [NEW BEST FP32!]"

                if int8_active:
                    model_int8.eval()
                    acc_q, std_q, auc_q, eer_q, _ = evaluate_lfw_cached(
                        lambda x: model_int8(x, enable_quant=True), pairs, unique_paths, eval_t1, eval_t2, device
                    )
                    gap = acc_q - acc_f
                    msg += f"\n  >> [EVAL Ep {epoch:4d}] INT8: {acc_q:.2f}% ± {std_q:.2f}% (AUC {auc_q:.4f}, EER {eer_q:.2f}%) | Gap: {gap:+.2f}%"
                    if acc_q > best_acc_int8:
                        best_acc_int8 = acc_q
                        torch.save(model_int8.state_dict(), os.path.join(w_int8_dir, "best_s2d_qat_int8.pt"))
                        msg += " [NEW BEST INT8!]"
                else:
                    acc_q = std_q = auc_q = eer_q = gap = None

                print(msg, flush=True)
                save_state()
                append_csv(csv_path, {
                    "Timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "Epoch": epoch,
                    "Elapsed_Mins": f"{mins:.2f}",
                    "Loss_FP32": f"{avg_lf:.5f}",
                    "LFW_FP32": f"{acc_f:.2f}",
                    "Std_FP32": f"{std_f:.2f}",
                    "AUC_FP32": f"{auc_f:.4f}",
                    "EER_FP32": f"{eer_f:.2f}",
                    "Loss_INT8": f"{avg_lq:.5f}" if avg_lq is not None else "N/A",
                    "LFW_INT8": f"{acc_q:.2f}" if acc_q is not None else "N/A",
                    "Std_INT8": f"{std_q:.2f}" if std_q is not None else "N/A",
                    "AUC_INT8": f"{auc_q:.4f}" if auc_q is not None else "N/A",
                    "EER_INT8": f"{eer_q:.2f}" if eer_q is not None else "N/A",
                    "Gap_INT8_vs_FP32": f"{gap:+.2f}" if gap is not None else "N/A",
                })
                plot_progress_curve(csv_path, curve_path)

    except KeyboardInterrupt:
        print("\n" + "=" * 78)
        print("[!] Đã nhận lệnh dừng [Ctrl + C] từ người dùng! Đang lưu an toàn toàn bộ kết quả...")
        save_state()
        plot_progress_curve(csv_path, curve_path)

        best_q_path = os.path.join(w_int8_dir, "best_s2d_qat_int8.pt")
        if int8_active and model_int8 is not None and os.path.exists(best_q_path):
            print("[*] Đang kiểm tra Bit-True IntegerOnlyGoldenModel & xuất gói phần cứng S2D INT8...", flush=True)
            model_int8.load_state_dict(torch.load(best_q_path, map_location=device))
            golden = IntegerOnlyGoldenModel(model_int8, device)
            acc_g, std_g, auc_g, eer_g, th_g = evaluate_lfw_cached(
                lambda x: F.normalize(
                    golden.forward_int8(torch.round(x * 127.0).clamp(-127, 127).to(torch.int8)).float(),
                    p=2, dim=1
                ),
                pairs, unique_paths, eval_t1, eval_t2, device
            )
            print(f"[+] Bit-True INT8 Golden LFW: {acc_g:.2f}% ± {std_g:.2f}% | AUC: {auc_g:.4f} | EER: {eer_g:.2f}% | Th: {th_g:.3f}")
            export_s2d_hardware(
                model_int8,
                dataset.image_paths[0],
                hw_dir,
                device,
                {
                    "best_fp32_lfw_acc": round(best_acc_fp32, 2),
                    "best_qat_int8_lfw_acc": round(best_acc_int8, 2),
                    "bit_true_int8_lfw_acc": round(acc_g, 2),
                    "bit_true_int8_std": round(std_g, 2),
                    "bit_true_int8_auc": round(auc_g, 4),
                    "bit_true_int8_eer": round(eer_g, 2),
                    "threshold": round(th_g, 3),
                    "stopped_at_epoch": epoch,
                },
            )
        print(f"[+] Đã lưu toàn bộ tại: {ws_dir}")
        print(f"    - Best FP32 : {best_acc_fp32:.2f}%")
        print(f"    - Best INT8 : {best_acc_int8:.2f}%")
        print("    (Lần sau chạy lại sẽ tự động RESUME tiếp từ đúng epoch này!)")
        print("=" * 78)


if __name__ == "__main__":
    main()
