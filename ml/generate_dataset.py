#!/usr/bin/env python3
"""Generate IK training data via forward kinematics.

Creates 60 000 (target_position -> joint_angles) examples with Gaussian noise,
splits into train / val / test, and saves CSVs.

KEY INSIGHT: IK is a multi-valued function. To make it learnable, we generate
positions from random joints, then solve IK analytically to pick the canonical
(smallest-norm) solution. This ensures consistent target mapping.
"""

import numpy as np
import pandas as pd
import os
import argparse

# ─── Arm parameters (must match C++) ─────────────────────────────────────────
L1, L2, L3 = 0.30, 0.25, 0.15


def forward_kinematics(t1, t2, t3):
    """Vectorised FK -- accepts numpy arrays."""
    r = L2 * np.cos(t2) + L3 * np.cos(t2 + t3)
    z = L1 + L2 * np.sin(t2) + L3 * np.sin(t2 + t3)
    x = r * np.cos(t1)
    y = r * np.sin(t1)
    return x, y, z


def solve_ik_canonical(x, y, z):
    """Analytical IK returning the canonical (elbow-up, primary base) solution.
    
    This mirrors the C++ IKSolver logic to ensure consistent angle selection.
    Returns (theta1, theta2, theta3) or None if unreachable.
    """
    r_xy = np.sqrt(x**2 + y**2)
    
    # theta1 - base rotation
    if r_xy < 1e-10:
        theta1 = 0.0
    else:
        theta1 = np.arctan2(y, x)
    
    r_target = r_xy
    z_adj = z - L1
    d_sq = r_target**2 + z_adj**2
    
    # theta3 via law of cosines
    cos_t3 = (d_sq - L2**2 - L3**2) / (2.0 * L2 * L3)
    if abs(cos_t3) > 1.0 + 1e-10:
        return None
    cos_t3 = np.clip(cos_t3, -1.0, 1.0)
    
    # Pick elbow-up configuration (positive theta3)
    theta3 = np.arccos(cos_t3)
    
    k1 = L2 + L3 * np.cos(theta3)
    k2 = L3 * np.sin(theta3)
    theta2 = np.arctan2(z_adj, r_target) - np.arctan2(k2, k1)
    
    return theta1, theta2, theta3


def generate(num_samples: int = 60_000,
             noise_std: float = 0.001,
             seed: int = 42,
             out_dir: str = "data"):
    np.random.seed(seed)

    # Generate random joint angles and compute FK positions
    theta1_raw = np.random.uniform(-np.pi, np.pi, num_samples * 2)
    theta2_raw = np.random.uniform(-np.pi / 2, np.pi / 2, num_samples * 2)  # restrict shoulder
    theta3_raw = np.random.uniform(-np.pi, np.pi, num_samples * 2)

    x_raw, y_raw, z_raw = forward_kinematics(theta1_raw, theta2_raw, theta3_raw)

    # Solve IK canonically for each position to get consistent angles
    results = []
    for i in range(len(x_raw)):
        sol = solve_ik_canonical(x_raw[i], y_raw[i], z_raw[i])
        if sol is not None:
            t1, t2, t3 = sol
            # Verify FK roundtrip
            xv, yv, zv = forward_kinematics(t1, t2, t3)
            err = np.sqrt((xv - x_raw[i])**2 + (yv - y_raw[i])**2 + (zv - z_raw[i])**2)
            if err < 0.001:
                results.append((x_raw[i], y_raw[i], z_raw[i], t1, t2, t3))
        if len(results) >= num_samples:
            break

    print(f"Generated {len(results)} valid samples from {i+1} attempts")

    # Convert to arrays
    data = np.array(results)
    x, y, z = data[:, 0], data[:, 1], data[:, 2]
    theta1, theta2, theta3 = data[:, 3], data[:, 4], data[:, 5]

    # Add small Gaussian noise to positions to simulate sensor error.
    x += np.random.normal(0, noise_std, len(results))
    y += np.random.normal(0, noise_std, len(results))
    z += np.random.normal(0, noise_std, len(results))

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

    print(f"Saved {n} samples -> {out_dir}/")
    print(f"  Train : {t_end}")
    print(f"  Val   : {v_end - t_end}")
    print(f"  Test  : {n - v_end}")
    print(f"  x in [{x.min():.3f}, {x.max():.3f}]")
    print(f"  y in [{y.min():.3f}, {y.max():.3f}]")
    print(f"  z in [{z.min():.3f}, {z.max():.3f}]")
    print(f"  theta1 in [{theta1.min():.3f}, {theta1.max():.3f}]")
    print(f"  theta2 in [{theta2.min():.3f}, {theta2.max():.3f}]")
    print(f"  theta3 in [{theta3.min():.3f}, {theta3.max():.3f}]")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", type=int, default=60_000)
    parser.add_argument("--noise",   type=float, default=0.001)
    parser.add_argument("--seed",    type=int, default=42)
    parser.add_argument("--out",     type=str, default="data")
    args = parser.parse_args()
    generate(args.samples, args.noise, args.seed, args.out)
