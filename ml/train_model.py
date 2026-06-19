#!/usr/bin/env python3
"""Train a neural network for inverse kinematics.

Architecture : MLP  3 → 256 → 256 → 128 → 64 → 3
Loss         : α · MSE(joint_angles) + (1−α) · MSE(FK_position_error)
Optimiser    : Adam with ReduceLROnPlateau
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

import numpy as np
import pandas as pd
import os
import json
import time
import argparse

# ─── Arm constants (must match C++) ──────────────────────────────────────────
L1, L2, L3 = 0.30, 0.25, 0.15


def fk_batch(t1, t2, t3):
    """Differentiable vectorised FK for PyTorch tensors."""
    r = L2 * torch.cos(t2) + L3 * torch.cos(t2 + t3)
    z = L1 + L2 * torch.sin(t2) + L3 * torch.sin(t2 + t3)
    x = r * torch.cos(t1)
    y = r * torch.sin(t1)
    return torch.stack([x, y, z], dim=-1)


# ─── Dataset ─────────────────────────────────────────────────────────────────

class IKDataset(Dataset):
    def __init__(self, csv_path):
        df = pd.read_csv(csv_path)
        self.positions = torch.tensor(
            df[["x", "y", "z"]].values, dtype=torch.float32)
        self.angles = torch.tensor(
            df[["theta1", "theta2", "theta3"]].values, dtype=torch.float32)

    def __len__(self):
        return len(self.positions)

    def __getitem__(self, idx):
        return self.positions[idx], self.angles[idx]


# ─── Model ───────────────────────────────────────────────────────────────────

class IKNet(nn.Module):
    def __init__(self, hidden=(256, 256, 128, 64), dropout=0.1):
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


# ─── Training ────────────────────────────────────────────────────────────────

def train(data_dir="data", model_dir="models",
          epochs=200, batch_size=512, lr=1e-3,
          alpha=0.5, patience=20, device=None):
    """
    alpha : weight for joint-angle MSE  (1−alpha for FK-position MSE).
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    train_ds = IKDataset(f"{data_dir}/train.csv")
    val_ds   = IKDataset(f"{data_dir}/val.csv")
    train_dl = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                          num_workers=0, pin_memory=True)
    val_dl   = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                          num_workers=0, pin_memory=True)

    model = IKNet().to(device)
    opt   = optim.Adam(model.parameters(), lr=lr)
    sched = optim.lr_scheduler.ReduceLROnPlateau(
                opt, mode="min", factor=0.5, patience=7)

    os.makedirs(model_dir, exist_ok=True)
    best_val, wait = float("inf"), 0
    history = {"train_loss": [], "val_loss": [],
               "val_angle_mse": [], "val_pos_mse": []}

    for epoch in range(1, epochs + 1):
        # ── Train ────────────────────────────────────────────────────────
        model.train()
        train_loss_sum, n_train = 0.0, 0
        for pos, ang in train_dl:
            pos, ang = pos.to(device), ang.to(device)
            pred = model(pos)

            angle_loss = nn.functional.mse_loss(pred, ang)
            fk_pred = fk_batch(pred[:, 0], pred[:, 1], pred[:, 2])
            pos_loss = nn.functional.mse_loss(fk_pred, pos)
            loss = alpha * angle_loss + (1 - alpha) * pos_loss

            opt.zero_grad()
            loss.backward()
            opt.step()

            train_loss_sum += loss.item() * len(pos)
            n_train += len(pos)

        # ── Validate ─────────────────────────────────────────────────────
        model.eval()
        val_loss_sum, val_ang_sum, val_pos_sum, n_val = 0, 0, 0, 0
        with torch.no_grad():
            for pos, ang in val_dl:
                pos, ang = pos.to(device), ang.to(device)
                pred = model(pos)

                angle_loss = nn.functional.mse_loss(pred, ang)
                fk_pred = fk_batch(pred[:, 0], pred[:, 1], pred[:, 2])
                pos_loss = nn.functional.mse_loss(fk_pred, pos)
                loss = alpha * angle_loss + (1 - alpha) * pos_loss

                val_loss_sum += loss.item() * len(pos)
                val_ang_sum  += angle_loss.item() * len(pos)
                val_pos_sum  += pos_loss.item() * len(pos)
                n_val += len(pos)

        train_avg = train_loss_sum / n_train
        val_avg   = val_loss_sum / n_val
        val_ang   = val_ang_sum / n_val
        val_pos   = val_pos_sum / n_val

        history["train_loss"].append(train_avg)
        history["val_loss"].append(val_avg)
        history["val_angle_mse"].append(val_ang)
        history["val_pos_mse"].append(val_pos)

        sched.step(val_avg)

        if epoch % 10 == 0 or epoch == 1:
            print(f"Epoch {epoch:3d}  "
                  f"train={train_avg:.6f}  val={val_avg:.6f}  "
                  f"ang_mse={val_ang:.6f}  pos_mse={val_pos:.6f}")

        # ── Early stopping ───────────────────────────────────────────────
        if val_avg < best_val:
            best_val = val_avg
            wait = 0
            torch.save(model.state_dict(), f"{model_dir}/best_model.pth")
        else:
            wait += 1
            if wait >= patience:
                print(f"Early stopping at epoch {epoch}")
                break

    # Save training history.
    with open(f"{model_dir}/training_history.json", "w") as f:
        json.dump(history, f, indent=2)

    # Save final model.
    torch.save(model.state_dict(), f"{model_dir}/final_model.pth")
    print(f"\nBest validation loss: {best_val:.6f}")
    print(f"Model saved to {model_dir}/")
    return model


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data",    default="data")
    parser.add_argument("--models",  default="models")
    parser.add_argument("--epochs",  type=int,   default=200)
    parser.add_argument("--batch",   type=int,   default=512)
    parser.add_argument("--lr",      type=float, default=1e-3)
    parser.add_argument("--alpha",   type=float, default=0.5)
    parser.add_argument("--patience",type=int,   default=20)
    args = parser.parse_args()

    train(args.data, args.models, args.epochs, args.batch,
          args.lr, args.alpha, args.patience)
