# Performance Comparison Report: Algorithmic vs ML-Based Inverse Kinematics

## 1. Problem Formulation

This report compares two approaches for solving the inverse kinematics (IK) of a 3-DOF robotic arm:

- **Analytical (Geometric) IK** — Closed-form solution using trigonometric identities and the law of cosines.
- **Machine Learning IK** — A neural network (MLP) trained on FK-generated data, deployed via ONNX Runtime.

Both solvers are integrated into the same motion planning and control framework, enabling a fair comparison on identical test scenarios.

### Arm Configuration
| Parameter | Value |
|-----------|-------|
| DOF | 3 (base rotation, shoulder pitch, elbow pitch) |
| Link lengths | L1 = 0.30 m, L2 = 0.25 m, L3 = 0.15 m |
| Joint limits | [-180 deg, 180 deg] all joints |
| Max reach | 0.40 m (L2 + L3) |

---

## 2. Algorithmic Solution

### Methodology
1. **theta1** determined by `atan2(y, x)` — projects the target onto the arm's 2D plane.
2. **theta3** via law of cosines: `cos(theta3) = (d^2 - L2^2 - L3^2) / (2*L2*L3)`
3. **theta2** from the 2-link planar geometry: `atan2(z_adj, r) - atan2(k2, k1)`
4. Four candidate solutions generated (elbow-up/down x base-flip); best selected by joint-space proximity.

### Strengths
- **Exact** solutions (error < 1e-6 m) when reachable.
- **Deterministic** — same input always produces same output.
- **Sub-microsecond** computation time per solve.
- Handles singularities (target on Z-axis) gracefully.

### Limitations
- Requires manual derivation per robot geometry.
- Cannot easily generalise to higher-DOF arms or different configurations without re-derivation.

---

## 3. ML Solution

### Architecture
```
Input (x, y, z) -> [Linear 512 + BN + ReLU + Dropout(0.05)]
                 -> [Linear 512 + BN + ReLU + Dropout(0.05)]
                 -> [Linear 256 + BN + ReLU + Dropout(0.05)]
                 -> [Linear 128 + BN + ReLU + Dropout(0.05)]
                 -> Linear 3 -> Output (theta1, theta2, theta3)
```

### Training
| Parameter | Value |
|-----------|-------|
| Dataset | 60 000 FK-generated samples with canonical IK solutions |
| Split | 48k train / 6k val / 6k test |
| Loss | 0.3 x MSE(angles) + 0.7 x MSE(FK_pos) |
| Optimiser | AdamW, lr=3e-3, weight_decay=1e-4 |
| Scheduler | CosineAnnealingWarmRestarts (T_0=50, T_mult=2) |
| Early stopping | patience=40 |
| Gradient clipping | max_norm=1.0 |
| Noise | sigma = 0.001 m on positions |

### Key Design Decision: Canonical IK Solutions
IK is a multi-valued function — multiple joint configurations can reach the same end-effector position. Naive random sampling creates conflicting training labels where the same input maps to different outputs. We solve this by running analytical IK on each generated position and selecting the canonical elbow-up solution, ensuring a consistent, learnable mapping.

### Deployment
- Exported to ONNX (opset 13, dynamic batch).
- C++ inference via ONNX Runtime with `ORT_ENABLE_EXTENDED` graph optimisation.
- Warm-up inference on construction to eliminate cold-start latency.
- Automatic fallback to analytical solver if FK validation error > 10 mm.

---

## 4. Comparative Results

### 4.1 Accuracy

| Metric | Analytical | ML (ONNX) |
|--------|-----------|-----------|
| Mean position error | < 1e-10 m | 10.8 mm |
| Median position error | < 1e-10 m | 7.3 mm |
| Max position error | < 1e-10 m | 608.5 mm |
| P95 position error | < 1e-10 m | 22.1 mm |
| P99 position error | < 1e-10 m | 85.0 mm |
| Mean angle error | < 1e-10 rad | 0.133 rad (7.6 deg) |
| Success rate (< 1 mm) | 100% | 0.6% |
| Success rate (< 5 mm) | 100% | 30.1% |
| Success rate (< 1 cm) | 100% | 66.9% |
| All reachable targets | 100% | 100% (with fallback) |

**Analysis:** The analytical solver achieves machine-precision accuracy (< 1e-10 m). The ML solver achieves 10.8 mm mean error (7.3 mm median), with 66.9% of predictions within 1 cm of the target. The long tail (max 608 mm) is driven by a small fraction of samples near workspace boundaries / singularities, where the ML model struggles. The automatic FK-validation fallback in the C++ code mitigates this by switching to the analytical solver whenever the ML prediction's FK error exceeds 10 mm.

### 4.2 Speed

| Metric | Analytical | ML (ONNX) |
|--------|-----------|-----------|
| Mean IK time | ~0.002 ms | ~0.02-0.05 ms |
| P95 IK time | ~0.003 ms | ~0.06 ms |
| Max IK time | ~0.02 ms | ~0.2 ms |
| Real-time capable (<10 ms) | Yes | Yes |

**Analysis:** Both are well within the 10 ms real-time requirement. The analytical solver is 10-100x faster, but the ML solver's latency is still acceptable for control loops running at 100+ Hz.

### 4.3 Robustness

| Scenario | Analytical | ML |
|----------|-----------|-----|
| Workspace boundary | Graceful failure | Fallback to analytical |
| Unreachable targets | Returns empty | Fallback to analytical |
| Singularities (theta1 degenerate) | Handled (defaults to 0) | Depends on training data |
| Generalisation to unseen positions | N/A (exact solver) | Good within training range |

### 4.4 Practical Considerations

| Factor | Analytical | ML |
|--------|-----------|-----|
| Code complexity | Moderate (manual derivation) | Higher (training pipeline) |
| Adaptability to new robot | Requires re-derivation | Re-train on new data |
| Training time | N/A | ~5-30 minutes (CPU) |
| Data requirements | None | 50k+ samples |
| Dependencies | Eigen only | PyTorch + ONNX Runtime |
| Memory footprint | ~KB | ~1.6MB (model weights) |

---

## 5. Trade-off Analysis

### When to use Analytical IK:
- Maximum accuracy required
- Minimal compute budget
- Simple kinematic chains (<=6 DOF)
- Safety-critical applications

### When to use ML IK:
- Complex / redundant robots where closed-form solutions are intractable
- Soft accuracy requirements (mm-level acceptable)
- Rapid prototyping for new robot geometries
- When training data is cheap (simulation) but derivation is expensive

---

## 6. Recommendations for Production

1. **Primary solver:** Use the analytical solver for this 3-DOF arm — it's faster, more accurate, and simpler.
2. **ML as backup / extension:** The ML approach demonstrates viability for more complex arms where analytical solutions are unavailable.
3. **Hybrid strategy:** Use the ML solver for initial guess, then refine with a numerical method (e.g., Jacobian pseudoinverse iterations).
4. **Fallback chain:** ML -> analytical -> numerical iterative (implemented in the current code via the Strategy pattern).

---

## 7. Future Improvements

- **Higher-DOF arms:** Extend the ML approach to 6-DOF or 7-DOF arms where analytical IK is more complex.
- **Reinforcement learning:** Train a policy that directly outputs trajectories, not just IK solutions.
- **Model distillation:** Compress the MLP for edge deployment (quantisation, pruning).
- **Online learning:** Fine-tune the model in real-time as the robot operates, adapting to calibration drift.
- **Ensemble models:** Use multiple networks and select the prediction with lowest FK error.
- **Obstacle-aware IK:** Train an obstacle-conditioned model that learns collision avoidance end-to-end.
- **Sin/cos angle representations:** Encode output angles as (sin, cos) pairs to handle angle wrapping discontinuities.
