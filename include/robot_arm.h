#pragma once

#include <Eigen/Dense>
#include <vector>
#include <cmath>

namespace roboarm {

// ─── Common Types ──────────────────────────────────────────────────────────────
using JointAngles = Eigen::Vector3d;  // θ1, θ2, θ3
using Position    = Eigen::Vector3d;  // x, y, z

// ─── Arm Configuration ────────────────────────────────────────────────────────
struct ArmConfig {
    double L1 = 0.30;   // Base-to-shoulder height (m)
    double L2 = 0.25;   // Upper arm length (m)
    double L3 = 0.15;   // Forearm length (m)
    double joint_min = -M_PI;
    double joint_max =  M_PI;
};

// ─── RobotArm ─────────────────────────────────────────────────────────────────
/// 3-DOF robotic arm: base rotation (Z), shoulder pitch (Y), elbow pitch (Y).
class RobotArm {
public:
    explicit RobotArm(const ArmConfig& config = ArmConfig{});

    /// Forward kinematics: joint angles → end-effector (x, y, z).
    Position forwardKinematics(const JointAngles& joints) const;

    /// Positions of [base, shoulder, elbow, end-effector].
    std::vector<Position> getJointPositions(const JointAngles& joints) const;

    /// 3×3 analytic Jacobian ∂p/∂q at the given configuration.
    Eigen::Matrix3d jacobian(const JointAngles& joints) const;

    /// True if every joint angle is within [joint_min, joint_max].
    bool isWithinJointLimits(const JointAngles& joints) const;

    /// Quick reachability check (distance-based).
    bool isReachable(const Position& target) const;

    const ArmConfig& config() const { return config_; }
    double maxReach() const { return config_.L2 + config_.L3; }

private:
    ArmConfig config_;
};

}  // namespace roboarm
