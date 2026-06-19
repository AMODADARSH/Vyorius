#include "motion_planner.h"
#include <cmath>
#include <algorithm>
#include <stdexcept>

namespace roboarm {

// ─── Quintic Polynomial Helpers ───────────────────────────────────────────────
// q(t)  = a0 + a1·t + a2·t² + a3·t³ + a4·t⁴ + a5·t⁵
// With boundary conditions:
//   q(0)=q0, q(T)=qf, q'(0)=q'(T)=0, q''(0)=q''(T)=0

double MotionPlanner::QuinticCoeffs::evaluate(double t) const {
    return a0 + t * (a1 + t * (a2 + t * (a3 + t * (a4 + t * a5))));
}
double MotionPlanner::QuinticCoeffs::evaluateVel(double t) const {
    return a1 + t * (2*a2 + t * (3*a3 + t * (4*a4 + t * 5*a5)));
}
double MotionPlanner::QuinticCoeffs::evaluateAccel(double t) const {
    return 2*a2 + t * (6*a3 + t * (12*a4 + t * 20*a5));
}

// ─── Construction ─────────────────────────────────────────────────────────────
MotionPlanner::MotionPlanner(const RobotArm& arm,
                             double max_velocity,
                             double max_acceleration,
                             double dt)
    : arm_(arm),
      max_velocity_(max_velocity),
      max_acceleration_(max_acceleration),
      dt_(dt) {}

MotionPlanner::QuinticCoeffs
MotionPlanner::computeQuintic(double q0, double qf, double T) const {
    QuinticCoeffs c{};
    c.a0 = q0;
    c.a1 = 0.0;
    c.a2 = 0.0;
    const double dq = qf - q0;
    const double T3 = T * T * T;
    const double T4 = T3 * T;
    const double T5 = T4 * T;
    c.a3 =  10.0 * dq / T3;
    c.a4 = -15.0 * dq / T4;
    c.a5 =   6.0 * dq / T5;
    return c;
}

// ─── Minimum Duration ─────────────────────────────────────────────────────────
// Peak velocity  of the quintic is 15/8 · |Δq|/T.
// Peak acceleration is 10√3/3 · |Δq|/T².

double MotionPlanner::computeMinDuration(const JointAngles& start,
                                          const JointAngles& end) const {
    double max_dq = 0.0;
    for (int i = 0; i < 3; ++i)
        max_dq = std::max(max_dq, std::abs(end[i] - start[i]));

    const double T_vel   = (15.0 / 8.0) * max_dq / max_velocity_;
    const double T_accel = std::sqrt(
        (10.0 * std::sqrt(3.0) / 3.0) * max_dq / max_acceleration_);

    return std::max({T_vel, T_accel, 0.1});   // minimum 100 ms
}

// ─── Single-Segment Trajectory ────────────────────────────────────────────────
Trajectory MotionPlanner::planTrajectory(const JointAngles& start,
                                          const JointAngles& end,
                                          double duration) const {
    if (duration <= 0.0)
        duration = computeMinDuration(start, end);

    QuinticCoeffs coeffs[3];
    for (int i = 0; i < 3; ++i)
        coeffs[i] = computeQuintic(start[i], end[i], duration);

    const int num_steps = static_cast<int>(std::ceil(duration / dt_)) + 1;
    Trajectory traj;
    traj.reserve(num_steps);

    for (int s = 0; s < num_steps; ++s) {
        const double t = std::min(s * dt_, duration);
        TrajectoryPoint pt;
        pt.time = t;
        for (int i = 0; i < 3; ++i) {
            pt.angles[i]        = coeffs[i].evaluate(t);
            pt.velocities[i]    = coeffs[i].evaluateVel(t);
            pt.accelerations[i] = coeffs[i].evaluateAccel(t);
        }
        pt.position = arm_.forwardKinematics(pt.angles);
        traj.push_back(pt);
    }
    return traj;
}

// ─── Multi-Segment Trajectory ─────────────────────────────────────────────────
Trajectory MotionPlanner::planMultiSegment(
        const std::vector<JointAngles>& waypoints,
        const std::vector<double>& durations) const {
    if (waypoints.size() < 2)
        throw std::invalid_argument("Need at least 2 waypoints");

    Trajectory full;
    double offset = 0.0;

    for (size_t i = 0; i + 1 < waypoints.size(); ++i) {
        double dur = (i < durations.size()) ? durations[i] : -1.0;
        auto seg = planTrajectory(waypoints[i], waypoints[i + 1], dur);

        for (auto& pt : seg) {
            if (i > 0 && pt.time == 0.0) continue;  // avoid duplicate knot
            pt.time += offset;
            full.push_back(pt);
        }
        offset = full.back().time;
    }
    return full;
}

}  // namespace roboarm
