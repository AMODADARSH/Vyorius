#pragma once

#include "robot_arm.h"
#include "ik_solver.h"
#include "motion_planner.h"
#include "obstacle.h"

#include <memory>
#include <string>
#include <chrono>
#include <optional>

namespace roboarm {

// ─── Control Result ───────────────────────────────────────────────────────────
struct ControlResult {
    bool        success              = false;
    Trajectory  trajectory;
    double      ik_solve_time_ms     = 0.0;
    double      planning_time_ms     = 0.0;
    double      total_time_ms        = 0.0;
    double      final_position_error = 0.0;
    std::string message;
};

// ─── IK Strategy (Strategy pattern) ──────────────────────────────────────────
class IKStrategy {
public:
    virtual ~IKStrategy() = default;
    virtual std::optional<IKSolution> solve(
        const Position& target, const JointAngles& current) const = 0;
    virtual std::string name() const = 0;
};

/// Wraps the geometric IKSolver as a strategy.
class AnalyticalIKStrategy : public IKStrategy {
public:
    explicit AnalyticalIKStrategy(const RobotArm& arm);
    std::optional<IKSolution> solve(
        const Position& target, const JointAngles& current) const override;
    std::string name() const override { return "Analytical"; }
private:
    IKSolver solver_;
};

// ─── Controller ───────────────────────────────────────────────────────────────
class Controller {
public:
    Controller(const RobotArm& arm, std::shared_ptr<IKStrategy> strategy);

    void setObstacles(const ObstacleChecker& checker);

    /// Plan and execute a move to @p target.
    ControlResult moveToTarget(const Position& target);

    const JointAngles& currentJoints() const { return current_joints_; }
    void  setCurrentJoints(const JointAngles& j) { current_joints_ = j; }
    std::string strategyName() const { return ik_strategy_->name(); }

private:
    RobotArm                    arm_;
    std::shared_ptr<IKStrategy> ik_strategy_;
    MotionPlanner               planner_;
    ObstacleChecker             obstacle_checker_;
    JointAngles                 current_joints_;

    Trajectory avoidObstacles(const JointAngles& start, const JointAngles& end);
    std::optional<JointAngles> findAvoidanceWaypoint(
        const JointAngles& start, const JointAngles& end);
};

}  // namespace roboarm
