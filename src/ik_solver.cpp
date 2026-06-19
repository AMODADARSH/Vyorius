#include "ik_solver.h"
#include <cmath>
#include <algorithm>
#include <limits>

namespace roboarm {

IKSolver::IKSolver(const RobotArm& arm, double tolerance)
    : arm_(arm), tolerance_(tolerance) {}

// ─── helpers ──────────────────────────────────────────────────────────────────

JointAngles IKSolver::normalizeAngles(const JointAngles& angles) const {
    JointAngles n = angles;
    for (int i = 0; i < 3; ++i) {
        while (n[i] >  M_PI) n[i] -= 2.0 * M_PI;
        while (n[i] < -M_PI) n[i] += 2.0 * M_PI;
    }
    return n;
}

void IKSolver::tryAddSolution(const JointAngles& angles,
                               const Position& target,
                               std::vector<IKSolution>& solutions) const {
    JointAngles norm = normalizeAngles(angles);
    if (!arm_.isWithinJointLimits(norm)) return;

    Position fk  = arm_.forwardKinematics(norm);
    double   err = (fk - target).norm();
    if (err < tolerance_)
        solutions.push_back({norm, err, true});
}

// ─── solve ────────────────────────────────────────────────────────────────────
// Geometric IK for a 3-DOF arm with base rotation + 2-link planar sub-problem.
//
// 1.  θ1 = atan2(y, x)           (also try the π-flipped base direction)
// 2.  Project target into arm plane → 2-link IK (law of cosines)
//     cos(θ3) = (d² − L2² − L3²) / (2·L2·L3)
//     θ2      = atan2(z_adj, r) − atan2(L3·sin θ3, L2 + L3·cos θ3)
// 3.  Two elbow configs per base direction → up to 4 solutions.

std::vector<IKSolution> IKSolver::solve(const Position& target) const {
    std::vector<IKSolution> solutions;

    const double x = target.x(), y = target.y(), z = target.z();
    const double r_xy = std::hypot(x, y);
    const auto&  cfg  = arm_.config();

    // --- θ1 candidates ------------------------------------------------
    double theta1_opts[2];
    int    n_theta1 = 1;

    if (r_xy < 1e-10) {                       // singularity: target on Z
        theta1_opts[0] = 0.0;
    } else {
        theta1_opts[0] = std::atan2(y, x);     // primary
        theta1_opts[1] = std::atan2(-y, -x);   // flipped (reach "behind")
        n_theta1 = 2;
    }

    for (int t1i = 0; t1i < n_theta1; ++t1i) {
        double theta1   = theta1_opts[t1i];
        double r_target = (t1i == 0) ? r_xy : -r_xy;
        double z_adj    = z - cfg.L1;

        double d_sq = r_target * r_target + z_adj * z_adj;
        double d    = std::sqrt(d_sq);

        // law of cosines for θ3
        double cos_t3 = (d_sq - cfg.L2 * cfg.L2 - cfg.L3 * cfg.L3)
                      / (2.0 * cfg.L2 * cfg.L3);
        if (std::abs(cos_t3) > 1.0 + 1e-10) continue;   // unreachable
        cos_t3 = std::clamp(cos_t3, -1.0, 1.0);

        double theta3_opts[2] = { std::acos(cos_t3), -std::acos(cos_t3) };

        for (double theta3 : theta3_opts) {
            double k1 = cfg.L2 + cfg.L3 * std::cos(theta3);
            double k2 = cfg.L3 * std::sin(theta3);
            double theta2 = std::atan2(z_adj, r_target) - std::atan2(k2, k1);

            tryAddSolution({theta1, theta2, theta3}, target, solutions);
        }
    }

    return solutions;
}

// ─── solveBest ────────────────────────────────────────────────────────────────
std::optional<IKSolution> IKSolver::solveBest(const Position& target,
                                               const JointAngles& current) const {
    auto sols = solve(target);
    if (sols.empty()) return std::nullopt;

    return *std::min_element(sols.begin(), sols.end(),
        [&](const IKSolution& a, const IKSolution& b) {
            return (a.angles - current).norm() < (b.angles - current).norm();
        });
}

}  // namespace roboarm
