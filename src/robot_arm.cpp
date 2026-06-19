#include "robot_arm.h"
#include <cmath>
#include <stdexcept>

namespace roboarm {

RobotArm::RobotArm(const ArmConfig& config) : config_(config) {}

// ─── Forward Kinematics ───────────────────────────────────────────────────────
// Convention:
//   Joint 1 (θ1): base rotation about Z at the origin.
//   Joint 2 (θ2): shoulder pitch about Y (at height L1).
//   Joint 3 (θ3): elbow pitch about Y.
//
// In the arm plane (r–z, where r = √(x²+y²)):
//   end-effector r = L2·cos(θ2) + L3·cos(θ2+θ3)
//   end-effector z = L1 + L2·sin(θ2) + L3·sin(θ2+θ3)
// Then x = r·cos(θ1), y = r·sin(θ1).

Position RobotArm::forwardKinematics(const JointAngles& joints) const {
    const double t1 = joints[0], t2 = joints[1], t3 = joints[2];

    const double r = config_.L2 * std::cos(t2)
                   + config_.L3 * std::cos(t2 + t3);
    const double z = config_.L1
                   + config_.L2 * std::sin(t2)
                   + config_.L3 * std::sin(t2 + t3);

    return {r * std::cos(t1), r * std::sin(t1), z};
}

// ─── Joint Positions ──────────────────────────────────────────────────────────
std::vector<Position> RobotArm::getJointPositions(const JointAngles& joints) const {
    const double t1 = joints[0], t2 = joints[1], t3 = joints[2];
    const double c1 = std::cos(t1), s1 = std::sin(t1);

    std::vector<Position> pos;
    pos.reserve(4);

    // 0 — base
    pos.emplace_back(0.0, 0.0, 0.0);

    // 1 — shoulder
    pos.emplace_back(0.0, 0.0, config_.L1);

    // 2 — elbow
    const double r2 = config_.L2 * std::cos(t2);
    const double z2 = config_.L1 + config_.L2 * std::sin(t2);
    pos.emplace_back(r2 * c1, r2 * s1, z2);

    // 3 — end-effector
    pos.push_back(forwardKinematics(joints));

    return pos;
}

// ─── Analytic Jacobian ────────────────────────────────────────────────────────
Eigen::Matrix3d RobotArm::jacobian(const JointAngles& joints) const {
    const double t1 = joints[0], t2 = joints[1], t3 = joints[2];
    const double c1 = std::cos(t1), s1 = std::sin(t1);
    const double c2 = std::cos(t2), s2 = std::sin(t2);
    const double c23 = std::cos(t2 + t3), s23 = std::sin(t2 + t3);

    const double r = config_.L2 * c2 + config_.L3 * c23;

    Eigen::Matrix3d J;
    // ∂x/∂θ
    J(0, 0) = -r * s1;
    J(0, 1) = (-config_.L2 * s2 - config_.L3 * s23) * c1;
    J(0, 2) = -config_.L3 * s23 * c1;
    // ∂y/∂θ
    J(1, 0) =  r * c1;
    J(1, 1) = (-config_.L2 * s2 - config_.L3 * s23) * s1;
    J(1, 2) = -config_.L3 * s23 * s1;
    // ∂z/∂θ
    J(2, 0) = 0.0;
    J(2, 1) = config_.L2 * c2 + config_.L3 * c23;
    J(2, 2) = config_.L3 * c23;

    return J;
}

// ─── Joint Limits ─────────────────────────────────────────────────────────────
bool RobotArm::isWithinJointLimits(const JointAngles& joints) const {
    for (int i = 0; i < 3; ++i)
        if (joints[i] < config_.joint_min || joints[i] > config_.joint_max)
            return false;
    return true;
}

// ─── Reachability ─────────────────────────────────────────────────────────────
bool RobotArm::isReachable(const Position& target) const {
    const double r_xy  = std::hypot(target.x(), target.y());
    const double z_adj = target.z() - config_.L1;
    const double d     = std::hypot(r_xy, z_adj);

    return d <= (config_.L2 + config_.L3) &&
           d >= std::abs(config_.L2 - config_.L3);
}

}  // namespace roboarm
