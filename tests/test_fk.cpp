// ─── Forward Kinematics Unit Tests ────────────────────────────────────────────
#include "robot_arm.h"
#include <iostream>
#include <cmath>
#include <cassert>

using namespace roboarm;

#define ASSERT_NEAR(a, b, tol) do { \
    if (std::abs((a) - (b)) > (tol)) { \
        std::cerr << "  FAIL  " << #a << " = " << (a) \
                  << "  expected ≈ " << (b) << "  (tol=" << (tol) << ")\n"; \
        assert(false); \
    } \
} while(0)

#define RUN(name) do { std::cout << "  " << #name << " ... "; name(); \
                       std::cout << "PASS\n"; } while(0)

// ─── Tests ────────────────────────────────────────────────────────────────────

void test_zero_config() {
    RobotArm arm;
    auto p = arm.forwardKinematics({0, 0, 0});
    // θ1=θ2=θ3=0 → end-effector at (L2+L3, 0, L1)
    ASSERT_NEAR(p.x(), 0.40, 1e-10);  // 0.25 + 0.15
    ASSERT_NEAR(p.y(), 0.00, 1e-10);
    ASSERT_NEAR(p.z(), 0.30, 1e-10);  // L1
}

void test_base_rotation() {
    RobotArm arm;
    auto p = arm.forwardKinematics({M_PI / 2, 0, 0});
    ASSERT_NEAR(p.x(), 0.00, 1e-10);
    ASSERT_NEAR(p.y(), 0.40, 1e-10);
    ASSERT_NEAR(p.z(), 0.30, 1e-10);
}

void test_shoulder_up() {
    RobotArm arm;
    auto p = arm.forwardKinematics({0, M_PI / 2, 0});
    // arm plane: r = L2·cos(π/2) + L3·cos(π/2) = 0
    //            z = L1 + L2·sin(π/2) + L3·sin(π/2) = 0.3 + 0.25 + 0.15 = 0.7
    ASSERT_NEAR(p.x(), 0.00, 1e-10);
    ASSERT_NEAR(p.z(), 0.70, 1e-10);
}

void test_elbow_fold() {
    RobotArm arm;
    auto p = arm.forwardKinematics({0, 0, M_PI});
    // θ3=π → forearm folds back:  r = L2·cos0 + L3·cos(π) = 0.25 − 0.15 = 0.10
    ASSERT_NEAR(p.x(), 0.10, 1e-10);
    ASSERT_NEAR(p.z(), 0.30, 1e-10);
}

void test_joint_positions_count() {
    RobotArm arm;
    auto jpos = arm.getJointPositions({0.5, 0.3, -0.2});
    assert(jpos.size() == 4);   // base, shoulder, elbow, end-effector
    // First must be origin.
    ASSERT_NEAR(jpos[0].norm(), 0.0, 1e-10);
    // Shoulder at (0,0,L1).
    ASSERT_NEAR(jpos[1].z(), 0.30, 1e-10);
}

void test_jacobian_numerically() {
    RobotArm arm;
    JointAngles q(0.3, -0.5, 0.8);
    auto J = arm.jacobian(q);

    const double h = 1e-7;
    for (int j = 0; j < 3; ++j) {
        JointAngles qp = q, qm = q;
        qp[j] += h; qm[j] -= h;
        Position dp = (arm.forwardKinematics(qp) - arm.forwardKinematics(qm)) / (2*h);
        for (int i = 0; i < 3; ++i)
            ASSERT_NEAR(J(i, j), dp[i], 1e-4);
    }
}

void test_joint_limits() {
    RobotArm arm;
    assert(arm.isWithinJointLimits({0, 0, 0}));
    assert(arm.isWithinJointLimits({M_PI, -M_PI, M_PI}));
    assert(!arm.isWithinJointLimits({M_PI + 0.1, 0, 0}));
}

void test_reachability() {
    RobotArm arm;
    assert(arm.isReachable({0.20, 0.10, 0.35}));
    assert(!arm.isReachable({5.0, 0.0, 0.0}));  // too far
}

// ─── Runner ───────────────────────────────────────────────────────────────────
int main() {
    std::cout << "=== FK Tests ===\n";
    RUN(test_zero_config);
    RUN(test_base_rotation);
    RUN(test_shoulder_up);
    RUN(test_elbow_fold);
    RUN(test_joint_positions_count);
    RUN(test_jacobian_numerically);
    RUN(test_joint_limits);
    RUN(test_reachability);
    std::cout << "All FK tests passed.\n";
    return 0;
}
