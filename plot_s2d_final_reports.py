# -*- coding: utf-8 -*-
"""
Xuất 2 biểu đồ báo cáo chuẩn 2 khung (ROC Curve + Face Separation Distribution)
theo phong cách tối giản, sắc nét cho nhánh FP32 và nhánh Bit-True Full-INT8
của mô hình TinyMobileFaceNet Space-to-Depth (64x64 -> 32x32x12).
"""

import os
import sys
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_curve, auc

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)

from train_lfw_distill import read_lfw_pairs
from train_qat_int8 import TinyMobileFaceNet32_QAT, IntegerOnlyGoldenModel
from train_s2d_parallel_fp32_int8 import build_s2d_fp32, prepare_eval_cache


@torch.no_grad()
def evaluate_full_metrics(forward_fn, pairs, unique_paths, tensor_orig, tensor_flip, device, batch_size=256):
    emb_map = {}
    n = len(unique_paths)
    for i in range(0, n, batch_size):
        x1 = tensor_orig[i:i + batch_size].to(device, non_blocking=True)
        x2 = tensor_flip[i:i + batch_size].to(device, non_blocking=True)
        v = F.normalize(forward_fn(x1) + forward_fn(x2), p=2, dim=1).cpu().numpy()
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
        accs.append(np.mean((fold_scores[val_idx] >= best_th) == fold_labels[val_idx]) * 100.0)

    all_s = np.concatenate(fold_scores)
    all_l = np.concatenate(fold_labels)
    fpr, tpr, ths = roc_curve(all_l, all_s)
    roc_auc = auc(fpr, tpr)
    fnr = 1.0 - tpr
    eer_idx = np.nanargmin(np.abs(fnr - fpr))
    eer = (fpr[eer_idx] + fnr[eer_idx]) / 2.0 * 100.0
    best_th_all = float(ths[eer_idx])
    return {
        "acc_mean": float(np.mean(accs)),
        "acc_std": float(np.std(accs)),
        "auc": float(roc_auc),
        "eer": float(eer),
        "threshold": best_th_all,
        "fpr": fpr,
        "tpr": tpr,
        "scores": all_s,
        "labels": all_l,
    }


def plot_clean_2panel(tag_short, model_label, x_hist_label, metrics, save_paths):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.9), dpi=240)
    fig.patch.set_facecolor("white")

    # Panel 1: ROC Curve (đúng phong cách ảnh mẫu)
    ax1.plot(
        metrics["fpr"], metrics["tpr"],
        color="#1a73e8", linewidth=2.2,
        label=f"{model_label} (AUC = {metrics['auc']:.4f})"
    )
    ax1.plot([0, 1], [0, 1], color="#6c757d", linestyle="--", linewidth=0.9, alpha=0.8)
    eer_pt = metrics["eer"] / 100.0
    ax1.scatter(
        [eer_pt], [1.0 - eer_pt],
        color="#e60000", s=46, zorder=5,
        label=f"EER = {metrics['eer']:.2f}%"
    )
    ax1.set_title(f"{tag_short} LFW ROC Curve (Accuracy: {metrics['acc_mean']:.2f}%)", fontsize=11.5, fontweight="bold", pad=8)
    ax1.set_xlabel("False Positive Rate (FPR)", fontsize=10, fontweight="bold")
    ax1.set_ylabel("True Positive Rate (TPR)", fontsize=10, fontweight="bold")
    ax1.set_xlim(-0.02, 1.02)
    ax1.set_ylim(-0.02, 1.02)
    ax1.grid(True, linestyle="-", linewidth=0.5, color="#e0e0e0")
    ax1.legend(loc="lower right", fontsize=9, framealpha=0.95)

    # Panel 2: Face Separation Distribution (đúng phong cách ảnh mẫu)
    same = metrics["scores"][metrics["labels"] == 1]
    diff = metrics["scores"][metrics["labels"] == 0]
    ax2.hist(diff, bins=55, density=True, alpha=0.65, color="#dc3545", label=f"Impostor (Diff Person, N={len(diff)})")
    ax2.hist(same, bins=55, density=True, alpha=0.65, color="#2e8b57", label=f"Genuine (Same Person, N={len(same)})")
    ax2.axvline(
        metrics["threshold"], color="#222222", linestyle="--", linewidth=1.7,
        label=f"Optimal Thresh = {metrics['threshold']:.3f}"
    )
    ax2.set_title(f"{tag_short} Face Separation Distribution (LFW 6,000 Pairs)", fontsize=11.5, fontweight="bold", pad=8)
    ax2.set_xlabel(x_hist_label, fontsize=10, fontweight="bold")
    ax2.set_ylabel("Probability Density", fontsize=10, fontweight="bold")
    ax2.grid(True, linestyle="-", linewidth=0.5, color="#e0e0e0")
    ax2.legend(loc="upper left", fontsize=8.8, framealpha=0.95)

    plt.tight_layout(pad=1.6)
    for sp in save_paths:
        os.makedirs(os.path.dirname(sp), exist_ok=True)
        plt.savefig(sp, dpi=240, facecolor="white")
        print(f"[+] Đã xuất biểu đồ: {sp}", flush=True)
    plt.close(fig)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ws_dir = os.path.join(SCRIPT_DIR, "s2d_training_workspace")
    docs_dir = os.path.join(SCRIPT_DIR, "docs")
    fp32_w = os.path.join(ws_dir, "weights_fp32", "best_s2d_fp32.pt")
    int8_w = os.path.join(ws_dir, "weights_int8", "best_s2d_qat_int8.pt")

    data_root = os.path.normpath(os.path.join(SCRIPT_DIR, "..", "Python", "lfw_dataset"))
    aligned_dir = os.path.join(data_root, "lfw_aligned_retina_112")
    pairs_path = os.path.join(data_root, "pairs.txt")

    pairs = read_lfw_pairs(pairs_path, aligned_dir)
    unique_paths, eval_t1, eval_t2 = prepare_eval_cache(pairs)

    # 1. FP32
    model_fp32 = build_s2d_fp32(embedding_size=128, use_bn=True).to(device)
    model_fp32.load_state_dict(torch.load(fp32_w, map_location=device))
    model_fp32.eval()
    m_fp32 = evaluate_full_metrics(lambda x: model_fp32(x), pairs, unique_paths, eval_t1, eval_t2, device)
    print(f"[FP32] LFW: {m_fp32['acc_mean']:.2f}% ± {m_fp32['acc_std']:.2f}% | AUC: {m_fp32['auc']:.4f} | EER: {m_fp32['eer']:.2f}% | Th: {m_fp32['threshold']:.3f}")

    plot_clean_2panel(
        tag_short="FP32",
        model_label="TinyMobileFaceNet-S2D FP32",
        x_hist_label="Cosine Similarity Score (FP32 Output)",
        metrics=m_fp32,
        save_paths=[
            os.path.join(ws_dir, "report_s2d_fp32_final.png"),
            os.path.join(docs_dir, "report_s2d_fp32_final.png"),
        ],
    )

    # 2. Bit-True Full-INT8
    model_qat = TinyMobileFaceNet32_QAT(model_fp32.fold_bn()).to(device)
    model_qat.load_state_dict(torch.load(int8_w, map_location=device))
    model_qat.eval()
    golden = IntegerOnlyGoldenModel(model_qat, device)

    m_int8 = evaluate_full_metrics(
        lambda x: F.normalize(
            golden.forward_int8(torch.round(x * 127.0).clamp(-127, 127).to(torch.int8)).float(),
            p=2, dim=1
        ),
        pairs, unique_paths, eval_t1, eval_t2, device
    )
    print(f"[BIT-TRUE INT8] LFW: {m_int8['acc_mean']:.2f}% ± {m_int8['acc_std']:.2f}% | AUC: {m_int8['auc']:.4f} | EER: {m_int8['eer']:.2f}% | Th: {m_int8['threshold']:.3f}")

    plot_clean_2panel(
        tag_short="Full-INT8",
        model_label="TinyMobileFaceNet-S2D INT8",
        x_hist_label="Cosine Similarity Score (Integer-Only INT8 Output)",
        metrics=m_int8,
        save_paths=[
            os.path.join(ws_dir, "report_s2d_int8_final.png"),
            os.path.join(docs_dir, "report_s2d_int8_final.png"),
        ],
    )


if __name__ == "__main__":
    main()
