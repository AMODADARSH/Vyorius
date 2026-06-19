#pragma once

#include "robot_arm.h"
#include <optional>
#include <vector>

namespace roboarm {

// ─── IK Solution ──────────────────────────────────────────────────────────────
struct IKSolution {
    JointAngles angles;
    double      position_error;   // FK(angles) − target  (metres)
    bool        is_valid;
};

// ─── Analytical / Geometric IK Solver ─────────────────────────────────────────
class IKSolver {
public:
    /// @param tolerance  Max acceptable FK error (m) for a valid solution.
    explicit IKSolver(const RobotArm& arm, double tolerance = 1e-6);

    /// Return **all** valid IK solutions (elbow-up / elbow-down × base flip).
    std::vector<IKSolution> solve(const Position& target) const;

    /// Return the single best solution (smallest joint-space distance to @p current).
    std::optional<IKSolution> solveBest(
        const Position& target,
        const JointAngles& current = JointAngles::Zero()) const;

private:
    const RobotArm& arm_;
    double tolerance_;

    void tryAddSolution(const JointAngles& angles, const Position& target,
                        std::vector<IKSolution>& solutions) const;
    JointAngles normalizeAngles(const JointAngles& angles) const;
};

}  // namespace roboarm
