#pragma once

#include "robot_arm.h"
#include <vector>

namespace roboarm {

// ─── Trajectory Point ─────────────────────────────────────────────────────────
struct TrajectoryPoint {
    double      time;            // seconds
    JointAngles angles;          // rad
    JointAngles velocities;      // rad/s
    JointAngles accelerations;   // rad/s²
    Position    position;        // FK result (m)
};

using Trajectory = std::vector<TrajectoryPoint>;

// ─── Motion Planner (quintic polynomial interpolation) ────────────────────────
class MotionPlanner {
public:
    /// @param max_velocity     rad/s  per joint
    /// @param max_acceleration rad/s² per joint
    /// @param dt               trajectory sample period (s)
    explicit MotionPlanner(const RobotArm& arm,
                           double max_velocity     = 2.0,
                           double max_acceleration = 5.0,
                           double dt               = 0.01);

    /// Single-segment quintic trajectory.  duration ≤ 0 → auto-compute.
    Trajectory planTrajectory(const JointAngles& start,
                              const JointAngles& end,
                              double duration = -1.0) const;

    /// Multi-segment trajectory through a sequence of waypoints.
    Trajectory planMultiSegment(
        const std::vector<JointAngles>& waypoints,
        const std::vector<double>& durations = {}) const;

    /// Minimum duration that satisfies velocity / acceleration limits.
    double computeMinDuration(const JointAngles& start,
                              const JointAngles& end) const;

private:
    const RobotArm& arm_;
    double max_velocity_;
    double max_acceleration_;
    double dt_;

    struct QuinticCoeffs {
        double a0, a1, a2, a3, a4, a5;
        double evaluate(double t)      const;
        double evaluateVel(double t)   const;
        double evaluateAccel(double t) const;
    };

    QuinticCoeffs computeQuintic(double q0, double qf, double T) const;
};

}  // namespace roboarm
