#!/usr/bin/env python3
"""Generate IK training data via forward kinematics.

Creates 60 000 (target_position → joint_angles) examples with Gaussian noise,
splits into train / val / test, and saves CSVs.
"""

import numpy as np
import pandas as pd
import os
import argparse

# ─── Arm parameters (must match C++) ─────────────────────────────────────────
L1, L2, L3 = 0.30, 0.25, 0.15


def forward_kinematics(t1, t2, t3):
    """Vectorised FK — accepts numpy arrays."""
    r = L2 * np.cos(t2) + L3 * np.cos(t2 + t3)
    z = L1 + L2 * np.sin(t2) + L3 * np.sin(t2 + t3)
    x = r * np.cos(t1)
    y = r * np.sin(t1)
    return x, y, z


def generate(num_samples: int = 60_000,
             noise_std: float = 0.001,
             seed: int = 42,
             out_dir: str = "data"):
    np.random.seed(seed)

    # Random joint angles within limits [-π, π].
    theta1 = np.random.uniform(-np.pi, np.pi, num_samples)
    theta2 = np.random.uniform(-np.pi, np.pi, num_samples)
    theta3 = np.random.uniform(-np.pi, np.pi, num_samples)

    x, y, z = forward_kinematics(theta1, theta2, theta3)

    # Add small Gaussian noise to simulate sensor error.
    x += np.random.normal(0, noise_std, num_samples)
    y += np.random.normal(0, noise_std, num_samples)
    z += np.random.normal(0, noise_std, num_samples)

    df = pd.DataFrame({
        "x": x, "y": y, "z": z,
        "theta1": theta1, "theta2": theta2, "theta3": theta3,
    })

    # 80 / 10 / 10 split.
    n = len(df)
    idx = np.random.permutation(n)
    t_end, v_end = int(0.8 * n), int(0.9 * n)

    os.makedirs(out_dir, exist_ok=True)
    df.iloc[idx[:t_end]].to_csv(f"{out_dir}/train.csv", index=False)
    df.iloc[idx[t_end:v_end]].to_csv(f"{out_dir}/val.csv", index=False)
    df.iloc[idx[v_end:]].to_csv(f"{out_dir}/test.csv", index=False)
    df.to_csv(f"{out_dir}/full_dataset.csv", index=False)

    print(f"Generated {num_samples} samples -> {out_dir}/")
    print(f"  Train : {t_end}")
    print(f"  Val   : {v_end - t_end}")
    print(f"  Test  : {n - v_end}")
    print(f"  x ∈ [{x.min():.3f}, {x.max():.3f}]")
    print(f"  y ∈ [{y.min():.3f}, {y.max():.3f}]")
    print(f"  z ∈ [{z.min():.3f}, {z.max():.3f}]")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", type=int, default=60_000)
    parser.add_argument("--noise",   type=float, default=0.001)
    parser.add_argument("--seed",    type=int, default=42)
    parser.add_argument("--out",     type=str, default="data")
    args = parser.parse_args()
    generate(args.samples, args.noise, args.seed, args.out)
