#include "obstacle.h"
#include <cmath>
#include <algorithm>

namespace roboarm {

void ObstacleChecker::addObstacle(const Obstacle& o)  { obstacles_.push_back(o); }
void ObstacleChecker::clearObstacles()                 { obstacles_.clear(); }

// ─── Primitive Tests ──────────────────────────────────────────────────────────

bool ObstacleChecker::isPointInSphere(const Position& p,
                                       const SphereObstacle& s,
                                       double m) const {
    return (p - s.center).norm() < (s.radius + m);
}

bool ObstacleChecker::isPointInBox(const Position& p,
                                    const BoxObstacle& b,
                                    double m) const {
    return p.x() >= b.min_corner.x() - m && p.x() <= b.max_corner.x() + m &&
           p.y() >= b.min_corner.y() - m && p.y() <= b.max_corner.y() + m &&
           p.z() >= b.min_corner.z() - m && p.z() <= b.max_corner.z() + m;
}

double ObstacleChecker::distToSphere(const Position& p,
                                      const SphereObstacle& s) const {
    return std::max(0.0, (p - s.center).norm() - s.radius);
}

double ObstacleChecker::distToBox(const Position& p,
                                   const BoxObstacle& b) const {
    Position closest;
    closest.x() = std::clamp(p.x(), b.min_corner.x(), b.max_corner.x());
    closest.y() = std::clamp(p.y(), b.min_corner.y(), b.max_corner.y());
    closest.z() = std::clamp(p.z(), b.min_corner.z(), b.max_corner.z());
    return (p - closest).norm();
}

// ─── Point / Segment / Arm Collision ──────────────────────────────────────────

bool ObstacleChecker::isColliding(const Position& point, double margin) const {
    for (const auto& obs : obstacles_) {
        bool hit = std::visit([&](const auto& o) -> bool {
            using T = std::decay_t<decltype(o)>;
            if constexpr (std::is_same_v<T, SphereObstacle>)
                return isPointInSphere(point, o, margin);
            else
                return isPointInBox(point, o, margin);
        }, obs);
        if (hit) return true;
    }
    return false;
}

bool ObstacleChecker::isSegmentColliding(const Position& start,
                                          const Position& end,
                                          double margin,
                                          int num_samples) const {
    for (int i = 0; i <= num_samples; ++i) {
        const double t = static_cast<double>(i) / num_samples;
        if (isColliding(start + t * (end - start), margin))
            return true;
    }
    return false;
}

bool ObstacleChecker::isArmColliding(const RobotArm& arm,
                                      const JointAngles& joints,
                                      double margin) const {
    auto jpos = arm.getJointPositions(joints);
    for (size_t i = 0; i + 1 < jpos.size(); ++i)
        if (isSegmentColliding(jpos[i], jpos[i + 1], margin))
            return true;
    return false;
}

// ─── Potential-Field Repulsive Force ──────────────────────────────────────────

Position ObstacleChecker::computeRepulsiveForce(const Position& point,
                                                 double influence_dist,
                                                 double gain) const {
    Position force = Position::Zero();

    for (const auto& obs : obstacles_) {
        double dist = std::visit([&](const auto& o) -> double {
            using T = std::decay_t<decltype(o)>;
            if constexpr (std::is_same_v<T, SphereObstacle>)
                return distToSphere(point, o);
            else
                return distToBox(point, o);
        }, obs);

        if (dist < influence_dist && dist > 1e-6) {
            Position center = std::visit([](const auto& o) -> Position {
                using T = std::decay_t<decltype(o)>;
                if constexpr (std::is_same_v<T, SphereObstacle>)
                    return o.center;
                else
                    return (o.min_corner + o.max_corner) / 2.0;
            }, obs);

            Position dir = (point - center).normalized();
            double   mag = gain * (1.0 / dist - 1.0 / influence_dist) / (dist * dist);
            force += mag * dir;
        }
    }
    return force;
}

}  // namespace roboarm
