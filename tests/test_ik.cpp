// ─── Inverse Kinematics Unit Tests ────────────────────────────────────────────
#include "robot_arm.h"
#include "ik_solver.h"
#include <iostream>
#include <cmath>
#include <cassert>
#include <random>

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

void test_roundtrip_zero() {
    RobotArm arm;
    IKSolver ik(arm);
    Position target = arm.forwardKinematics({0, 0, 0});
    auto sol = ik.solveBest(target);
    assert(sol.has_value());
    Position recovered = arm.forwardKinematics(sol->angles);
    ASSERT_NEAR((recovered - target).norm(), 0.0, 1e-6);
}

void test_roundtrip_random() {
    RobotArm arm;
    IKSolver ik(arm);
    std::mt19937 rng(123);
    std::uniform_real_distribution<double> dist(-M_PI, M_PI);

    for (int i = 0; i < 500; ++i) {
        JointAngles q(dist(rng), dist(rng), dist(rng));
        Position target = arm.forwardKinematics(q);
        auto sol = ik.solveBest(target, q);
        assert(sol.has_value());
        Position recovered = arm.forwardKinematics(sol->angles);
        ASSERT_NEAR((recovered - target).norm(), 0.0, 1e-5);
    }
}

void test_multiple_solutions() {
    RobotArm arm;
    IKSolver ik(arm);
    Position target = arm.forwardKinematics({0.5, 0.3, -0.4});
    auto sols = ik.solve(target);
    // Expect at least 2 (elbow-up / elbow-down).
    assert(sols.size() >= 2);
    for (const auto& s : sols) {
        Position fk = arm.forwardKinematics(s.angles);
        ASSERT_NEAR((fk - target).norm(), 0.0, 1e-6);
    }
}

void test_unreachable() {
    RobotArm arm;
    IKSolver ik(arm);
    assert(!ik.solveBest({5.0, 0.0, 0.0}).has_value());
}

void test_singularity_above() {
    RobotArm arm;
    IKSolver ik(arm);
    // Target directly above base → θ1 is degenerate.
    Position target(0.0, 0.0, 0.7);   // L1 + L2 + L3 = 0.7
    auto sol = ik.solveBest(target);
    assert(sol.has_value());
    Position fk = arm.forwardKinematics(sol->angles);
    ASSERT_NEAR((fk - target).norm(), 0.0, 1e-5);
}

void test_best_is_closest() {
    RobotArm arm;
    IKSolver ik(arm);
    JointAngles current(0.1, 0.2, -0.3);
    Position target = arm.forwardKinematics({0.5, 0.3, -0.4});

    auto all  = ik.solve(target);
    auto best = ik.solveBest(target, current);
    if (!best.has_value()) { std::cerr << "  FAIL  no best solution\n"; assert(false); }

    // Verify best is the one closest to current.
    double best_dist = (best->angles - current).norm();
    for (size_t i = 0; i < all.size(); ++i) {
        double d = (all[i].angles - current).norm();
        if (d < best_dist - 1e-10) {
            std::cerr << "  FAIL  solution " << i << " is closer than best\n";
            assert(false);
        }
    }
}

// ─── Runner ───────────────────────────────────────────────────────────────────
int main() {
    std::cout << "=== IK Tests ===\n";
    RUN(test_roundtrip_zero);
    RUN(test_roundtrip_random);
    RUN(test_multiple_solutions);
    RUN(test_unreachable);
    RUN(test_singularity_above);
    RUN(test_best_is_closest);
    std::cout << "All IK tests passed.\n";
    return 0;
}
