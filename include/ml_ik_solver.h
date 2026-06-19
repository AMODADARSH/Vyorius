#pragma once

#include "controller.h"
#include "robot_arm.h"
#include "ik_solver.h"

#include <string>
#include <memory>

#ifdef USE_ONNXRUNTIME
#include <onnxruntime_cxx_api.h>
#endif

namespace roboarm {

// ─── ML-based IK Strategy (ONNX Runtime inference) ───────────────────────────
class MLIKStrategy : public IKStrategy {
public:
    /// @param model_path  Path to the exported .onnx model file.
    MLIKStrategy(const RobotArm& arm, const std::string& model_path);
    ~MLIKStrategy() override;

    std::optional<IKSolution> solve(
        const Position& target, const JointAngles& current) const override;
    std::string name() const override { return "ML (ONNX)"; }

private:
    const RobotArm& arm_;
    double fallback_tolerance_ = 0.01;   // fall back to analytical if error > this

#ifdef USE_ONNXRUNTIME
    mutable Ort::Env                          env_;
    mutable std::unique_ptr<Ort::Session>     session_;
    Ort::AllocatorWithDefaultOptions          allocator_;
    std::vector<std::string>                  input_name_strs_;
    std::vector<std::string>                  output_name_strs_;
    std::vector<const char*>                  input_names_;
    std::vector<const char*>                  output_names_;

    void warmUp() const;
#endif

    IKSolver analytical_fallback_;
};

}  // namespace roboarm
