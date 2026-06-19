#!/usr/bin/env python3
"""Evaluate the trained IK model on the test set.

Reports mean / max / P95 position error, joint-angle error,
and generates comparison plots.
"""

import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import argparse
import os
import json

# ─── Arm constants ───────────────────────────────────────────────────────────
L1, L2, L3 = 0.30, 0.25, 0.15


def fk_np(t1, t2, t3):
    r = L2 * np.cos(t2) + L3 * np.cos(t2 + t3)
    z = L1 + L2 * np.sin(t2) + L3 * np.sin(t2 + t3)
    x = r * np.cos(t1)
    y = r * np.sin(t1)
    return np.stack([x, y, z], axis=-1)


class IKNet(nn.Module):
    def __init__(self, hidden=(512, 512, 256, 128), dropout=0.05):
        super().__init__()
        layers = []
        in_sz = 3
        for h in hidden:
            layers += [nn.Linear(in_sz, h), nn.BatchNorm1d(h),
                       nn.ReLU(), nn.Dropout(dropout)]
            in_sz = h
        layers.append(nn.Linear(in_sz, 3))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def evaluate(checkpoint="models/best_model.pth",
             test_csv="data/test.csv",
             out_dir="output"):
    os.makedirs(out_dir, exist_ok=True)

    # Load model
    model = IKNet()
    model.load_state_dict(torch.load(checkpoint, map_location="cpu"))
    model.eval()

    # Load test data
    df = pd.read_csv(test_csv)
    positions = torch.tensor(df[["x", "y", "z"]].values, dtype=torch.float32)
    gt_angles = df[["theta1", "theta2", "theta3"]].values

    with torch.no_grad():
        pred_angles = model(positions).numpy()

    # FK of predictions
    pred_pos = fk_np(pred_angles[:, 0], pred_angles[:, 1], pred_angles[:, 2])
    gt_pos   = df[["x", "y", "z"]].values

    # Errors
    pos_errors   = np.linalg.norm(pred_pos - gt_pos, axis=1)
    angle_errors = np.linalg.norm(pred_angles - gt_angles, axis=1)

    metrics = {
        "num_samples":     len(df),
        "mean_pos_error":  float(np.mean(pos_errors)),
        "max_pos_error":   float(np.max(pos_errors)),
        "p95_pos_error":   float(np.percentile(pos_errors, 95)),
        "p99_pos_error":   float(np.percentile(pos_errors, 99)),
        "median_pos_error":float(np.median(pos_errors)),
        "mean_angle_error":float(np.mean(angle_errors)),
        "max_angle_error": float(np.max(angle_errors)),
        "p95_angle_error": float(np.percentile(angle_errors, 95)),
        "success_rate_1mm":float(np.mean(pos_errors < 0.001) * 100),
        "success_rate_5mm":float(np.mean(pos_errors < 0.005) * 100),
        "success_rate_1cm":float(np.mean(pos_errors < 0.01) * 100),
    }

    print("=" * 60)
    print("  ML Model — Test Set Evaluation")
    print("=" * 60)
    for k, v in metrics.items():
        print(f"  {k:25s}: {v:.6f}")

    with open(f"{out_dir}/ml_eval_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    # ── Plots ────────────────────────────────────────────────────────────
    sns.set_theme(style="whitegrid", font_scale=1.1)
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # 1. Position error histogram
    axes[0, 0].hist(pos_errors * 1000, bins=80, color="#4C72B0", edgecolor="white")
    axes[0, 0].set_xlabel("Position Error (mm)")
    axes[0, 0].set_ylabel("Count")
    axes[0, 0].set_title("Position Error Distribution")
    axes[0, 0].axvline(np.mean(pos_errors) * 1000, color="red",
                       linestyle="--", label=f"Mean={np.mean(pos_errors)*1000:.2f} mm")
    axes[0, 0].legend()

    # 2. Angle error histogram
    axes[0, 1].hist(np.degrees(angle_errors), bins=80, color="#55A868", edgecolor="white")
    axes[0, 1].set_xlabel("Joint Angle Error (deg)")
    axes[0, 1].set_ylabel("Count")
    axes[0, 1].set_title("Joint Angle Error Distribution")

    # 3. Predicted vs ground truth (scatter per joint)
    for j, (name, color) in enumerate(zip(
            ["θ1", "θ2", "θ3"], ["#C44E52", "#4C72B0", "#55A868"])):
        axes[1, 0].scatter(np.degrees(gt_angles[:, j]),
                           np.degrees(pred_angles[:, j]),
                           s=1, alpha=0.3, color=color, label=name)
    axes[1, 0].plot([-180, 180], [-180, 180], "k--", lw=1)
    axes[1, 0].set_xlabel("Ground Truth (deg)")
    axes[1, 0].set_ylabel("Predicted (deg)")
    axes[1, 0].set_title("Predicted vs Ground Truth")
    axes[1, 0].legend(markerscale=5)

    # 4. Error vs distance from origin
    dist = np.linalg.norm(gt_pos, axis=1)
    axes[1, 1].scatter(dist, pos_errors * 1000, s=2, alpha=0.3, color="#8172B2")
    axes[1, 1].set_xlabel("Distance from Origin (m)")
    axes[1, 1].set_ylabel("Position Error (mm)")
    axes[1, 1].set_title("Error vs Target Distance")

    plt.tight_layout()
    plt.savefig(f"{out_dir}/ml_evaluation.png", dpi=150)
    plt.close()
    print(f"\nPlots saved -> {out_dir}/ml_evaluation.png")

    # ── Training loss curves ─────────────────────────────────────────────
    history_path = "models/training_history.json"
    if os.path.exists(history_path):
        with open(history_path) as f:
            hist = json.load(f)

        fig, ax = plt.subplots(figsize=(10, 5))
        ax.plot(hist["train_loss"], label="Train Loss", linewidth=2)
        ax.plot(hist["val_loss"],   label="Val Loss",   linewidth=2)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.set_title("Training & Validation Loss")
        ax.legend()
        ax.set_yscale("log")
        plt.tight_layout()
        plt.savefig(f"{out_dir}/training_curves.png", dpi=150)
        plt.close()
        print(f"Training curves -> {out_dir}/training_curves.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="models/best_model.pth")
    parser.add_argument("--test",       default="data/test.csv")
    parser.add_argument("--out",        default="output")
    args = parser.parse_args()
    evaluate(args.checkpoint, args.test, args.out)
