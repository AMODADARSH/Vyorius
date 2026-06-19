# 3-DOF Robotic Arm Control System

A command-and-control system for a simulated **3-DOF robotic arm** implemented using both **traditional algorithmic** and **machine-learning** approaches, with a comparative performance analysis.

---

## Architecture

```
Joint 1 (θ₁)  →  Base rotation   (Z-axis)     L₁ = 0.30 m
Joint 2 (θ₂)  →  Shoulder pitch  (Y-axis)     L₂ = 0.25 m
Joint 3 (θ₃)  →  Elbow pitch     (Y-axis)     L₃ = 0.15 m
```

| Component | Description |
|-----------|-------------|
| **Forward Kinematics** | Geometric FK with analytic Jacobian |
| **Inverse Kinematics** | Geometric solver (law of cosines, up to 4 solutions) |
| **Motion Planning** | Quintic polynomial interpolation with vel/accel limits |
| **Obstacle Avoidance** | Sphere + box collision detection, waypoint re-routing |
| **ML IK Solver** | 4-layer MLP 512→512→256→128 (PyTorch → ONNX → C++ inference) |
| **Controller** | Strategy pattern — swap algorithmic / ML solvers |

---

## Prerequisites

| Tool | Version |
|------|---------|
| **CMake** | ≥ 3.18 |
| **C++ compiler** | C++17 (MSVC 2019+, GCC 9+, Clang 10+) |
| **Python** | ≥ 3.8 (for ML training & visualisation) |
| **Git** | For Eigen auto-download |

> **Eigen** and **ONNX Runtime** are downloaded automatically by CMake — no manual installation required.

---

## Quick Start

### 1. Build the C++ Project

```bash
# From the project root:
mkdir build && cd build
cmake .. -DUSE_ONNXRUNTIME=ON
cmake --build . --config Release
```

On Windows with Visual Studio:
```powershell
mkdir build; cd build
cmake .. -G "Visual Studio 17 2022" -A x64 -DUSE_ONNXRUNTIME=ON
cmake --build . --config Release
```

### 2. Run Unit Tests

```bash
cd build
ctest --output-on-failure -C Release
```

### 3. Run the Algorithmic Demo

```bash
cd build
./Release/robotic_arm_algorithmic      # Windows: .\Release\robotic_arm_algorithmic.exe
```

This produces CSV results in `output/`.

### 4. Train the ML Model

```bash
# Install Python dependencies
pip install -r ml/requirements.txt

# Generate dataset (60 000 samples)
python ml/generate_dataset.py

# Train the neural network
python ml/train_model.py

# Export to ONNX
python ml/export_onnx.py
```

### 5. Run the ML Demo

```bash
cd build
./Release/robotic_arm_ml               # uses models/ik_model.onnx
```

### 6. Generate Visualisations

```bash
python ml/evaluate_model.py            # Evaluation plots
python ml/visualize.py                 # 3D arm animations, comparison charts
```

---

## Project Structure

```
├── CMakeLists.txt                 # Build system (Eigen + ONNX auto-download)
├── README.md
├── include/
│   ├── robot_arm.h                # FK, Jacobian, arm config
│   ├── ik_solver.h                # Geometric IK solver
│   ├── motion_planner.h           # Quintic trajectory planner
│   ├── obstacle.h                 # Collision detection + potential fields
│   ├── controller.h               # Control loop + strategy pattern
│   └── ml_ik_solver.h             # ONNX Runtime ML solver
├── src/
│   ├── robot_arm.cpp
│   ├── ik_solver.cpp
│   ├── motion_planner.cpp
│   ├── obstacle.cpp
│   ├── controller.cpp
│   ├── ml_ik_solver.cpp
│   ├── main_algorithmic.cpp       # Algorithmic demo + benchmark
│   └── main_ml.cpp                # ML demo + head-to-head comparison
├── tests/
│   ├── test_fk.cpp                # FK unit tests
│   ├── test_ik.cpp                # IK round-trip tests (500 random)
│   └── test_motion.cpp            # Trajectory planner tests
├── ml/
│   ├── requirements.txt
│   ├── generate_dataset.py        # 60k FK→IK training pairs
│   ├── train_model.py             # PyTorch training (MLP)
│   ├── export_onnx.py             # ONNX export + validation
│   ├── evaluate_model.py          # Test-set metrics + plots
│   └── visualize.py               # 3D animations + comparison charts
├── models/                        # Trained model files (.pth, .onnx)
├── data/                          # Generated datasets
├── output/                        # Runtime outputs (CSVs, plots, GIFs)
└── analysis/
    └── comparison_report.md       # Performance analysis report
```

---

## Key API Classes

### `RobotArm`
```cpp
Position forwardKinematics(const JointAngles& joints) const;
std::vector<Position> getJointPositions(const JointAngles& joints) const;
Eigen::Matrix3d jacobian(const JointAngles& joints) const;
```

### `IKSolver`
```cpp
std::vector<IKSolution> solve(const Position& target) const;
std::optional<IKSolution> solveBest(const Position& target, const JointAngles& current) const;
```

### `MotionPlanner`
```cpp
Trajectory planTrajectory(const JointAngles& start, const JointAngles& end, double duration) const;
Trajectory planMultiSegment(const std::vector<JointAngles>& waypoints) const;
```

### `Controller`
```cpp
ControlResult moveToTarget(const Position& target);
```

### `IKStrategy` (strategy pattern)
```cpp
class AnalyticalIKStrategy : public IKStrategy { ... };
class MLIKStrategy          : public IKStrategy { ... };
```

---

## ML Model Details

| Parameter | Value |
|-----------|-------|
| Architecture | MLP: 3 → 512 → 512 → 256 → 128 → 3 |
| Activation | ReLU + BatchNorm + Dropout(0.05) |
| Loss | 0.1 × MSE(angles) + 0.9 × MSE(FK position) |
| Optimiser | AdamW, lr=3e-3, CosineAnnealingWarmRestarts |
| Training data | 48 000 samples (80% of 60 000) |
| Validation data | 6 000 samples |
| Test data | 6 000 samples |
| Early stopping | patience = 40 epochs |

---

## Build Options

| CMake Option | Default | Description |
|--------------|---------|-------------|
| `USE_ONNXRUNTIME` | `ON` | Download & link ONNX Runtime for ML inference |

To build without ML support:
```bash
cmake .. -DUSE_ONNXRUNTIME=OFF
```

---

## License

This project is created as a technical assessment submission.
