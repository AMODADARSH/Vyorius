#pragma once

#include "robot_arm.h"
#include <vector>
#include <variant>
#include <string>

namespace roboarm {

// ─── Obstacle Primitives ──────────────────────────────────────────────────────
struct SphereObstacle {
    Position    center;
    double      radius;
    std::string name;
};

struct BoxObstacle {
    Position    min_corner;
    Position    max_corner;
    std::string name;
};

using Obstacle = std::variant<SphereObstacle, BoxObstacle>;

// ─── Collision & Potential-Field Checker ───────────────────────────────────────
class ObstacleChecker {
public:
    void addObstacle(const Obstacle& obstacle);
    void clearObstacles();

    /// Point-in-obstacle test (with safety margin).
    bool isColliding(const Position& point, double margin = 0.02) const;

    /// Segment collision test (uniform sampling).
    bool isSegmentColliding(const Position& start, const Position& end,
                            double margin = 0.02, int num_samples = 20) const;

    /// Full arm collision (checks every link segment).
    bool isArmColliding(const RobotArm& arm, const JointAngles& joints,
                        double margin = 0.02) const;

    /// Repulsive force from nearby obstacles (potential-field method).
    Position computeRepulsiveForce(const Position& point,
                                   double influence_distance = 0.1,
                                   double gain = 1.0) const;

    const std::vector<Obstacle>& obstacles() const { return obstacles_; }

private:
    std::vector<Obstacle> obstacles_;

    bool   isPointInSphere(const Position& p, const SphereObstacle& s, double m) const;
    bool   isPointInBox   (const Position& p, const BoxObstacle&    b, double m) const;
    double distToSphere   (const Position& p, const SphereObstacle& s) const;
    double distToBox      (const Position& p, const BoxObstacle&    b) const;
};

}  // namespace roboarm
