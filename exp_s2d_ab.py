# -*- coding: utf-8 -*-
"""
Thí nghiệm A/B có kiểm soát (Controlled A/B Benchmark):
So sánh trực tiếp trên cùng dữ liệu, cùng Augmentation, cùng Teacher, cùng Seed:
  - Model A (Baseline):      112x112 --(INTER_AREA)--> 32x32x3  -> TinyMobileFaceNet (stem in_c=3)
  - Model B (Space-to-Depth): 112x112 --(INTER_AREA)--> 64x64x3 --(S2D 2x)--> 32x32x12 -> TinyMobileFaceNet (stem in_c=12)

Tác giả: Nguyễn Sỹ Tuấn Anh
Lưu ý: Script hoàn toàn độc lập, không ghi đè bất kỳ trọng số chính nào trong weights/ hay hardware_export/.
"""

import os
import sys
import time
import copy
import random
import argparse
import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import roc_curve, auc

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from tiny_mobilefacenet import TinyMobileFaceNet32, ConvBlock
from train_lfw_distill import DistillationLoss, read_lfw_pairs


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def space_to_depth_2x(img_64):
    """Gập ảnh (64, 64, 3) thành (32, 32, 12) với 0 phép nhân (PixelUnshuffle r=2)."""
    return np.concatenate([
        img_64[0::2, 0::2, :],  # trên-trái
        img_64[0::2, 1::2, :],  # trên-phải
        img_64[1::2, 0::2, :],  # dưới-trái
        img_64[1::2, 1::2, :],  # dưới-phải
    ], axis=-1)


class PairedABDataset(Dataset):
    """Sinh đồng bộ (t_32, t_s2d, t_teacher) từ cùng 1 ảnh 112x112 đã preload vào RAM."""
    def __init__(self, aligned_dir, augment=True):
        self.image_paths = []
        for root, _, files in os.walk(aligned_dir):
            for f in files:
                if f.lower().endswith((".jpg", ".png", ".jpeg")):
                    self.image_paths.append(os.path.join(root, f))
        self.image_paths.sort()
        if not self.image_paths:
            raise RuntimeError(f"Không tìm thấy ảnh trong {aligned_dir}")
        self.augment = augment
        t0 = time.time()
        print(f"[+] Đang nạp {len(self.image_paths):,} ảnh 112x112 vào RAM để train siêu tốc...", flush=True)
        self.images = []
        for p in self.image_paths:
            img_bgr = cv2.imread(p)
            if img_bgr is None:
                img_rgb = np.zeros((112, 112, 3), dtype=np.uint8)
            else:
                img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            self.images.append(img_rgb)
        print(f"[+] Đã nạp xong vào RAM trong {time.time() - t0:.1f}s!", flush=True)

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

        # Nhánh A: Baseline 32x32x3
        img_32 = cv2.resize(img_rgb, (32, 32), interpolation=interp)
        t_a = (torch.from_numpy(img_32.transpose(2, 0, 1)).float() - 127.5) / 128.0

        # Nhánh B: 64x64x3 -> Space-to-Depth -> 32x32x12
        img_64 = cv2.resize(img_rgb, (64, 64), interpolation=interp)
        img_s2d = space_to_depth_2x(img_64)
        t_b = (torch.from_numpy(img_s2d.transpose(2, 0, 1)).float() - 127.5) / 128.0

        # Teacher: 112x112x3
        t_teacher = (torch.from_numpy(img_rgb.transpose(2, 0, 1)).float() - 127.5) / 128.0
        return t_a, t_b, t_teacher


def build_model_s2d(embedding_size=128, use_bn=True):
    """Tạo bản Space-to-Depth: chỉ đổi stem.in_c = 12, giữ nguyên 17 lớp sau."""
    model = TinyMobileFaceNet32(embedding_size=embedding_size, use_bn=use_bn)
    model.stem = ConvBlock(in_c=12, out_c=32, kernel_size=3, stride=2, padding=1, use_bn=use_bn)
    return model


@torch.no_grad()
def evaluate_lfw_ab(model, pairs, device, mode="baseline"):
    """Đánh giá chuẩn 10-Fold LFW (6,000 cặp, có Horizontal Flip TTA) cho cả 2 chế độ."""
    model.eval()
    unique_files = sorted(set(p[0] for fold in pairs for p in fold) | set(p[1] for fold in pairs for p in fold))

    # Trích xuất embedding theo batch để đánh giá cực nhanh trên GPU
    emb_map = {}
    batch_imgs, batch_flips, batch_paths = [], [], []
    bs = 128

    def flush():
        if not batch_paths:
            return
        x1 = torch.stack(batch_imgs).to(device)
        x2 = torch.stack(batch_flips).to(device)
        v = F.normalize(model(x1) + model(x2), p=2, dim=1).cpu().numpy()
        for p, vec in zip(batch_paths, v):
            emb_map[p] = vec
        batch_imgs.clear()
        batch_flips.clear()
        batch_paths.clear()

    for path in unique_files:
        img_bgr = cv2.imread(path)
        if img_bgr is None:
            img_rgb = np.zeros((112, 112, 3), dtype=np.uint8)
        else:
            img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

        if mode == "baseline":
            im = cv2.resize(img_rgb, (32, 32), interpolation=cv2.INTER_AREA)
            im_f = cv2.flip(im, 1)
            t1 = (torch.from_numpy(im.transpose(2, 0, 1)).float() - 127.5) / 128.0
            t2 = (torch.from_numpy(im_f.transpose(2, 0, 1)).float() - 127.5) / 128.0
        else:
            im64 = cv2.resize(img_rgb, (64, 64), interpolation=cv2.INTER_AREA)
            im64_f = cv2.flip(im64, 1)
            s1 = space_to_depth_2x(im64)
            s2 = space_to_depth_2x(im64_f)
            t1 = (torch.from_numpy(s1.transpose(2, 0, 1)).float() - 127.5) / 128.0
            t2 = (torch.from_numpy(s2.transpose(2, 0, 1)).float() - 127.5) / 128.0

        batch_imgs.append(t1)
        batch_flips.append(t2)
        batch_paths.append(path)
        if len(batch_paths) >= bs:
            flush()
    flush()

    fold_scores, fold_labels = [], []
    for fold in pairs:
        scores, labels = [], []
        for f1, f2, label in fold:
            scores.append(float(np.dot(emb_map[f1], emb_map[f2])))
            labels.append(label)
        fold_scores.append(np.array(scores))
        fold_labels.append(np.array(labels))

    fold_accs = []
    thresholds = np.arange(-1.0, 1.0, 0.005)
    for i in range(10):
        tr_s = np.concatenate([fold_scores[j] for j in range(10) if j != i])
        tr_l = np.concatenate([fold_labels[j] for j in range(10) if j != i])
        best_th, best_tr = 0.0, 0.0
        for th in thresholds:
            acc = np.mean((tr_s >= th) == tr_l)
            if acc > best_tr:
                best_tr, best_th = acc, th
        te_acc = np.mean((fold_scores[i] >= best_th) == fold_labels[i])
        fold_accs.append(te_acc * 100.0)

    all_s = np.concatenate(fold_scores)
    all_l = np.concatenate(fold_labels)
    fpr, tpr, ths = roc_curve(all_l, all_s)
    roc_auc = auc(fpr, tpr)
    fnr = 1.0 - tpr
    eer_idx = np.nanargmin(np.abs(fnr - fpr))
    eer = (fpr[eer_idx] + fnr[eer_idx]) / 2.0 * 100.0
    best_th_all = float(ths[eer_idx])

    return float(np.mean(fold_accs)), float(np.std(fold_accs)), float(roc_auc), float(eer), best_th_all


def main():
    parser = argparse.ArgumentParser(description="A/B Test: Baseline 32x32x3 vs Space-to-Depth 32x32x12")
    parser.add_argument("--epochs", type=int, default=30, help="Số epochs huấn luyện song song")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eval-every", type=int, default=10)
    args = parser.parse_args()

    set_seed(args.seed)
    script_dir = os.path.dirname(os.path.abspath(__file__))
    data_root = os.path.normpath(os.path.join(script_dir, "..", "Python", "lfw_dataset"))
    aligned_dir = os.path.join(data_root, "lfw_aligned_retina_112")
    pairs_path = os.path.join(data_root, "pairs.txt")
    teacher_path = os.path.normpath(os.path.join(script_dir, "..", "Python", "mobilefacenet_scripted.pt"))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dev_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print("=" * 72)
    print(f"THÍ NGHIỆM A/B: BASELINE (32x32x3) vs SPACE-TO-DEPTH (64->32x32x12)")
    print(f"- Thiết bị : {device} ({dev_name}) | Seed: {args.seed} | Epochs: {args.epochs}")
    print(f"- Dữ liệu  : {aligned_dir}")
    print("=" * 72)

    teacher = torch.jit.load(teacher_path, map_location=device)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad = False

    # Khởi tạo đồng bộ 2 mô hình (17 lớp sau khởi tạo giống hệt nhau để công bằng tuyệt đối)
    model_a = TinyMobileFaceNet32(embedding_size=128, use_bn=True).to(device)
    model_b = build_model_s2d(embedding_size=128, use_bn=True).to(device)
    state_a = model_a.state_dict()
    state_b = model_b.state_dict()
    for k in state_a:
        if not k.startswith("stem."):
            state_b[k] = state_a[k].clone()
    model_b.load_state_dict(state_b)

    params_a = sum(p.numel() for p in model_a.fold_bn().parameters())
    params_b = sum(p.numel() for p in model_b.fold_bn().parameters())
    print(f"[Params sau BN Folding] Model A (32x32x3): {params_a:,} | Model B (32x32x12): {params_b:,} (+{params_b - params_a:,})")

    dataset = PairedABDataset(aligned_dir, augment=True)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=0, pin_memory=True)
    pairs = read_lfw_pairs(pairs_path, aligned_dir)

    criterion = DistillationLoss(rel_weight=5.0)
    opt_a = torch.optim.AdamW(model_a.parameters(), lr=args.lr, weight_decay=1e-4)
    opt_b = torch.optim.AdamW(model_b.parameters(), lr=args.lr, weight_decay=1e-4)
    sch_a = torch.optim.lr_scheduler.CosineAnnealingLR(opt_a, T_max=args.epochs, eta_min=1e-5)
    sch_b = torch.optim.lr_scheduler.CosineAnnealingLR(opt_b, T_max=args.epochs, eta_min=1e-5)

    out_dir = os.path.join(script_dir, "exp_s2d_results")
    os.makedirs(out_dir, exist_ok=True)

    best_a, best_b = 0.0, 0.0
    t0 = time.time()

    for ep in range(1, args.epochs + 1):
        model_a.train()
        model_b.train()
        loss_a_sum, loss_b_sum, n_batches = 0.0, 0.0, 0

        for x_a, x_b, x_t in loader:
            x_a = x_a.to(device, non_blocking=True)
            x_b = x_b.to(device, non_blocking=True)
            x_t = x_t.to(device, non_blocking=True)

            with torch.no_grad():
                z_t = F.normalize(teacher(x_t), p=2, dim=1)

            # Update Model A
            opt_a.zero_grad()
            loss_a, _, _ = criterion(model_a(x_a), z_t)
            loss_a.backward()
            opt_a.step()

            # Update Model B
            opt_b.zero_grad()
            loss_b, _, _ = criterion(model_b(x_b), z_t)
            loss_b.backward()
            opt_b.step()

            loss_a_sum += loss_a.item()
            loss_b_sum += loss_b.item()
            n_batches += 1

        sch_a.step()
        sch_b.step()
        la = loss_a_sum / n_batches
        lb = loss_b_sum / n_batches
        elapsed = time.time() - t0
        print(f"Epoch [{ep:02d}/{args.epochs:02d}] ({elapsed:5.1f}s) | Loss A (32x32x3): {la:.5f} | Loss B (S2D 32x32x12): {lb:.5f} | Diff(B-A): {lb - la:+.5f}")

        if ep % args.eval_every == 0 or ep == args.epochs:
            acc_a, std_a, auc_a, eer_a, th_a = evaluate_lfw_ab(model_a, pairs, device, mode="baseline")
            acc_b, std_b, auc_b, eer_b, th_b = evaluate_lfw_ab(model_b, pairs, device, mode="s2d")
            print(f"  >> [LFW @ Ep {ep:02d}] Model A: {acc_a:.2f}% ± {std_a:.2f}% (AUC {auc_a:.4f}, EER {eer_a:.2f}%)")
            print(f"  >> [LFW @ Ep {ep:02d}] Model B: {acc_b:.2f}% ± {std_b:.2f}% (AUC {auc_b:.4f}, EER {eer_b:.2f}%) | Gain: {acc_b - acc_a:+.2f}%")
            if acc_a > best_a:
                best_a = acc_a
                torch.save(model_a.state_dict(), os.path.join(out_dir, "best_model_a_baseline.pt"))
            if acc_b > best_b:
                best_b = acc_b
                torch.save(model_b.state_dict(), os.path.join(out_dir, "best_model_b_s2d.pt"))

    print("\n" + "=" * 72)
    print(f"TỔNG KẾT A/B TEST ({args.epochs} EPOCHS, CÙNG SEED {args.seed}):")
    print(f"  - Best Model A (Baseline 32x32x3)         : {best_a:.2f}%")
    print(f"  - Best Model B (Space-to-Depth 32x32x12)  : {best_b:.2f}%  (Chênh lệch: {best_b - best_a:+.2f}%)")
    print(f"  - Tổng thời gian chạy                     : {(time.time() - t0)/60.0:.2f} phút")
    print("=" * 72)


if __name__ == "__main__":
    main()
