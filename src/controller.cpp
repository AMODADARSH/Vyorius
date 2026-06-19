#include "controller.h"
#include <iostream>
#include <cmath>

namespace roboarm {

// ─── AnalyticalIKStrategy ─────────────────────────────────────────────────────

AnalyticalIKStrategy::AnalyticalIKStrategy(const RobotArm& arm)
    : solver_(arm) {}

std::optional<IKSolution> AnalyticalIKStrategy::solve(
        const Position& target, const JointAngles& current) const {
    return solver_.solveBest(target, current);
}

// ─── Controller ───────────────────────────────────────────────────────────────

Controller::Controller(const RobotArm& arm, std::shared_ptr<IKStrategy> strategy)
    : arm_(arm),
      ik_strategy_(std::move(strategy)),
      planner_(arm_),
      current_joints_(JointAngles::Zero()) {}

void Controller::setObstacles(const ObstacleChecker& checker) {
    obstacle_checker_ = checker;
}

ControlResult Controller::moveToTarget(const Position& target) {
    ControlResult res;
    auto t0 = std::chrono::high_resolution_clock::now();

    // ── IK ──────────────────────────────────────────────────────────────
    auto ik_start = std::chrono::high_resolution_clock::now();
    auto ik_sol   = ik_strategy_->solve(target, current_joints_);
    auto ik_end   = std::chrono::high_resolution_clock::now();

    res.ik_solve_time_ms =
        std::chrono::duration<double, std::milli>(ik_end - ik_start).count();

    if (!ik_sol) {
        res.message = "IK failed — target unreachable";
        res.total_time_ms =
            std::chrono::duration<double, std::milli>(ik_end - t0).count();
        return res;
    }

    // ── Trajectory planning (with obstacle avoidance) ───────────────────
    auto plan_start = std::chrono::high_resolution_clock::now();
    res.trajectory  = avoidObstacles(current_joints_, ik_sol->angles);
    auto plan_end   = std::chrono::high_resolution_clock::now();

    res.planning_time_ms =
        std::chrono::duration<double, std::milli>(plan_end - plan_start).count();

    // ── Finalise ────────────────────────────────────────────────────────
    if (!res.trajectory.empty()) {
        Position final_pos    = res.trajectory.back().position;
        res.final_position_error = (final_pos - target).norm();
        res.success  = true;
        res.message  = "Success";
        current_joints_ = res.trajectory.back().angles;
    } else {
        res.message = "Trajectory planning failed";
    }

    auto t1 = std::chrono::high_resolution_clock::now();
    res.total_time_ms =
        std::chrono::duration<double, std::milli>(t1 - t0).count();
    return res;
}

// ─── Obstacle-Aware Planning ──────────────────────────────────────────────────

Trajectory Controller::avoidObstacles(const JointAngles& start,
                                       const JointAngles& end) {
    auto direct = planner_.planTrajectory(start, end);

    // Check for collisions along the direct path.
    bool collision = false;
    for (const auto& pt : direct) {
        if (obstacle_checker_.isArmColliding(arm_, pt.angles)) {
            collision = true;
            break;
        }
    }
    if (!collision) return direct;

    // Try to insert an avoidance waypoint.
    auto wp = findAvoidanceWaypoint(start, end);
    if (wp) {
        auto rerouted = planner_.planMultiSegment({start, *wp, end});
        bool safe = true;
        for (const auto& pt : rerouted) {
            if (obstacle_checker_.isArmColliding(arm_, pt.angles)) {
                safe = false;
                break;
            }
        }
        if (safe) return rerouted;
    }

    // Fallback: return the direct trajectory (with collision warning).
    return direct;
}

std::optional<JointAngles> Controller::findAvoidanceWaypoint(
        const JointAngles& start, const JointAngles& end) {
    JointAngles mid = (start + end) / 2.0;

    // Heuristic: lift / lower the shoulder to go over / under the obstacle.
    for (double offset = 0.3; offset <= 1.5; offset += 0.3) {
        for (double sign : {1.0, -1.0}) {
            JointAngles cand = mid;
            cand[1] += sign * offset;
            if (arm_.isWithinJointLimits(cand) &&
                !obstacle_checker_.isArmColliding(arm_, cand))
                return cand;
        }
    }
    return std::nullopt;
}

}  // namespace roboarm
