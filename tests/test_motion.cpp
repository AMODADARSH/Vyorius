// ─── Motion Planner Unit Tests ────────────────────────────────────────────────
#include "robot_arm.h"
#include "motion_planner.h"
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

void test_boundary_conditions() {
    RobotArm arm;
    MotionPlanner planner(arm);

    JointAngles start(0.0, 0.0, 0.0);
    JointAngles end(1.0, -0.5, 0.8);

    auto traj = planner.planTrajectory(start, end, 1.0);
    assert(!traj.empty());

    // Start: pos = start, vel = 0, accel = 0.
    auto& first = traj.front();
    for (int i = 0; i < 3; ++i) {
        ASSERT_NEAR(first.angles[i],        start[i], 1e-10);
        ASSERT_NEAR(first.velocities[i],    0.0,      1e-10);
        ASSERT_NEAR(first.accelerations[i], 0.0,      1e-10);
    }

    // End: pos = end, vel = 0, accel = 0.
    auto& last = traj.back();
    for (int i = 0; i < 3; ++i) {
        ASSERT_NEAR(last.angles[i],        end[i], 1e-6);
        ASSERT_NEAR(last.velocities[i],    0.0,    1e-6);
        ASSERT_NEAR(last.accelerations[i], 0.0,    1e-6);
    }
}

void test_monotonic_time() {
    RobotArm arm;
    MotionPlanner planner(arm);
    auto traj = planner.planTrajectory({0,0,0}, {1,-1,0.5});
    for (size_t i = 1; i < traj.size(); ++i)
        assert(traj[i].time > traj[i-1].time - 1e-12);
}

void test_fk_consistency() {
    RobotArm arm;
    MotionPlanner planner(arm);
    auto traj = planner.planTrajectory({0,0,0}, {0.5,0.3,-0.2});
    for (const auto& pt : traj) {
        Position fk = arm.forwardKinematics(pt.angles);
        ASSERT_NEAR((fk - pt.position).norm(), 0.0, 1e-10);
    }
}

void test_multi_segment() {
    RobotArm arm;
    MotionPlanner planner(arm);

    std::vector<JointAngles> waypoints = {
        {0, 0, 0}, {0.5, 0.3, -0.2}, {1.0, -0.5, 0.8}
    };
    auto traj = planner.planMultiSegment(waypoints);
    assert(traj.size() > 10);

    // First = first waypoint, last = last waypoint.
    for (int i = 0; i < 3; ++i) {
        ASSERT_NEAR(traj.front().angles[i], waypoints.front()[i], 1e-10);
        ASSERT_NEAR(traj.back().angles[i],  waypoints.back()[i],  1e-6);
    }

    // Time should be monotonically increasing.
    for (size_t i = 1; i < traj.size(); ++i)
        assert(traj[i].time >= traj[i-1].time - 1e-12);
}

void test_min_duration_positive() {
    RobotArm arm;
    MotionPlanner planner(arm);
    double d = planner.computeMinDuration({0,0,0}, {2.0, -1.5, 1.0});
    assert(d > 0.1);   // must be at least the 100 ms floor
}

void test_stationary_trajectory() {
    RobotArm arm;
    MotionPlanner planner(arm);
    JointAngles same(0.3, -0.2, 0.5);
    auto traj = planner.planTrajectory(same, same);
    // All points should be at the same angles.
    for (const auto& pt : traj)
        ASSERT_NEAR((pt.angles - same).norm(), 0.0, 1e-10);
}

// ─── Runner ───────────────────────────────────────────────────────────────────
int main() {
    std::cout << "=== Motion Planner Tests ===\n";
    RUN(test_boundary_conditions);
    RUN(test_monotonic_time);
    RUN(test_fk_consistency);
    RUN(test_multi_segment);
    RUN(test_min_duration_positive);
    RUN(test_stationary_trajectory);
    std::cout << "All motion planner tests passed.\n";
    return 0;
}
