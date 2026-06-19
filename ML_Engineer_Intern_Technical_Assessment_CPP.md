# Machine Learning Engineer Intern - Technical Assessment (C++ Applications)

> **Note:** You are welcome to use ChatGPT or other AI agents to assist you with this task. However, you should be fully aware of the logic and implementation details, as you may be asked to explain your approach.

## Task Overview

Develop a robotic arm control system using both traditional algorithmic and machine learning approaches, then compare their performance.

**Time Limit:** 5 days

## Problem Statement

Build a command and control system for a simulated 3-DOF robotic arm that can:

- Receive target position commands (x, y, z coordinates)
- Calculate inverse kinematics to reach the target
- Execute smooth motion trajectories
- Avoid workspace obstacles

You will implement this system in two ways:

1. Traditional algorithmic approach (analytical inverse kinematics)
2. Machine learning approach (neural network for IK solving)

Then compare performance, accuracy, and computational efficiency.

---

## Part 1: Traditional Algorithmic Solution

### Requirements

**Kinematic Model:**

- Implement forward kinematics for a 3-joint robotic arm
- Implement inverse kinematics solver using geometric or analytical methods
- Handle multiple possible joint configurations
- Validate solutions are within joint limits

**Motion Planning:**

- Generate smooth trajectories between current and target positions
- Implement joint-space or task-space interpolation
- Apply velocity and acceleration constraints
- Ensure continuous motion without jerky movements

**Obstacle Avoidance:**

- Define simple workspace obstacles (spheres or boxes)
- Check collision along planned trajectory
- Re-plan if collision detected
- Use simple avoidance strategy (potential fields or basic path planning)

**Control Loop:**

- Accept target position commands
- Solve IK for target pose
- Plan trajectory
- Output joint angles over time
- Provide position error feedback

### Implementation Requirements

Must be implemented in C++:

- Clean object-oriented design
- Modular code structure (separate classes for kinematics, planning, control)
- Efficient matrix operations (use Eigen library)
- Real-time capable (under 10ms per control cycle)

---

## Part 2: Machine Learning Solution

### Requirements

**Dataset Generation:**

- Generate training dataset from your algorithmic solution
- Create 50,000+ examples of (target_position → joint_angles)
- Include workspace constraints and joint limits
- Add noise to simulate real-world conditions
- Split into training, validation, and test sets

**Neural Network Model:**

- Design and train a neural network for inverse kinematics
- Input: target position (x, y, z)
- Output: joint angles (θ1, θ2, θ3)
- Choose appropriate architecture (MLP, possibly deeper networks)
- Implement in PyTorch or TensorFlow
- Train to minimize position error

**Model Optimization:**

- Export trained model to ONNX or similar format
- Implement C++ inference using ONNX Runtime or LibTorch
- Optimize for low latency inference
- Quantize model if needed for speed

**Integration:**

- Replace IK solver with ML model
- Keep the same motion planning and control framework
- Ensure real-time performance
- Handle edge cases where ML prediction is invalid

### ML Implementation Requirements

- Training code in Python (PyTorch/TensorFlow)
- Inference code in C++
- Model conversion pipeline
- Performance benchmarking tools

---

## Part 3: Comparison and Analysis

### Performance Metrics

Compare both approaches on:

**Accuracy:**

- Position error at target (euclidean distance)
- Joint angle error compared to ground truth
- Success rate in reaching targets
- Handling of edge cases and singularities

**Speed:**

- Computation time per IK solution
- End-to-end latency from command to motion
- Memory footprint
- CPU/GPU utilization

**Robustness:**

- Behavior near workspace boundaries
- Handling of unreachable targets
- Recovery from invalid configurations
- Generalization to unseen target positions

**Practical Considerations:**

- Code complexity and maintainability
- Training time and data requirements (ML)
- Ease of adaptation to different robot configurations
- Computational resource requirements

### Analysis Document

Write a technical report covering:

- Problem formulation and approach
- Algorithmic solution methodology
- ML model architecture and training process
- Comparative results with visualizations
- Trade-offs between approaches
- Recommendations for production deployment
- Future improvements

---

## Technical Specifications

### Robotic Arm Configuration

Use a simple 3-DOF arm with:

- Link 1: Base rotation (revolute joint)
- Link 2: Shoulder pitch (revolute joint)
- Link 3: Elbow pitch (revolute joint)
- Link lengths: L1=0.3m, L2=0.25m, L3=0.15m
- Joint limits: [-180°, 180°] for all joints
- Workspace: Approximately 0.7m radius hemisphere

### Development Environment

**Language:** C++17 or later

**Required Libraries:**

- Eigen (matrix operations)
- ONNX Runtime or LibTorch (ML inference)
- Optional: Matplotlib-cpp or similar (visualization)

**Python Libraries (for ML training):**

- PyTorch or TensorFlow
- NumPy, Pandas
- Matplotlib, Seaborn (visualization)
- ONNX (model export)

### Build System

Provide CMake configuration with:

- Clear dependency management
- Separate targets for algorithmic and ML versions
- Test executables
- Cross-platform support (Windows and Linux)

---

## Deliverables

### Code Repository

Your repository must include:

**Source Code:**

- C++ implementation of algorithmic solution
- Python ML training scripts
- C++ ML inference implementation
- Visualization/simulation code
- Unit tests for key components

**Models:**

- Trained neural network weights
- ONNX or TorchScript exported model
- Training configuration files

**Documentation:**

- README with setup and build instructions
- Architecture documentation
- API documentation for key classes
- Training procedure documentation

**Analysis:**

- Performance comparison report
- Benchmark results and visualizations
- Lessons learned and recommendations

---

## Demo Requirements

Provide demonstrations showing:

**Algorithmic Solution:**

- Robot reaching various target positions
- Smooth trajectory execution
- Obstacle avoidance behavior
- Handling of edge cases

**ML Solution:**

- Same scenarios using ML-based IK
- Comparison of trajectories
- Performance metrics overlay

**Comparative Analysis:**

- Side-by-side execution
- Timing comparisons
- Error analysis
- Failure case examples

Can be video recordings or interactive demos.

---

## Important Notes

**Focus Areas:**

- Working implementations in both approaches
- Fair and thorough comparison
- Real-time C++ performance
- Clear, well-documented code

**Common Pitfalls to Avoid:**

- Over-complicated IK solutions
- ML model that doesn't converge
- Poor C++ integration of ML model
- Insufficient comparison and analysis
- Missing edge case handling

**What We're Looking For:**

- Strong C++ programming skills
- Understanding of robotics fundamentals
- Practical ML implementation ability
- Critical thinking in approach comparison
- Clean, professional code

---

## Submission

Create a GitHub repository with all code, models, and documentation.
