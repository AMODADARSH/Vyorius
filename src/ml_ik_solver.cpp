#include "ml_ik_solver.h"
#include <iostream>
#include <cmath>
#include <array>

namespace roboarm {

// ═══════════════════════════════════════════════════════════════════════════════
//  Build with ONNX Runtime
// ═══════════════════════════════════════════════════════════════════════════════
#ifdef USE_ONNXRUNTIME

MLIKStrategy::MLIKStrategy(const RobotArm& arm, const std::string& model_path)
    : arm_(arm),
      env_(ORT_LOGGING_LEVEL_WARNING, "RoboArmML"),
      analytical_fallback_(arm)
{
    Ort::SessionOptions opts;
    opts.SetIntraOpNumThreads(1);
    opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_EXTENDED);

    // Windows needs a wide string; other platforms use char*.
#ifdef _WIN32
    std::wstring wpath(model_path.begin(), model_path.end());
    session_ = std::make_unique<Ort::Session>(env_, wpath.c_str(), opts);
#else
    session_ = std::make_unique<Ort::Session>(env_, model_path.c_str(), opts);
#endif

    // Cache input / output names.
    for (size_t i = 0; i < session_->GetInputCount(); ++i) {
        auto n = session_->GetInputNameAllocated(i, allocator_);
        input_name_strs_.emplace_back(n.get());
    }
    for (size_t i = 0; i < session_->GetOutputCount(); ++i) {
        auto n = session_->GetOutputNameAllocated(i, allocator_);
        output_name_strs_.emplace_back(n.get());
    }
    for (auto& s : input_name_strs_)  input_names_.push_back(s.c_str());
    for (auto& s : output_name_strs_) output_names_.push_back(s.c_str());

    warmUp();
}

MLIKStrategy::~MLIKStrategy() = default;

void MLIKStrategy::warmUp() const {
    // Dummy inference to force JIT / memory allocation on first call.
    solve(Position(0.1, 0.1, 0.35), JointAngles::Zero());
}

std::optional<IKSolution> MLIKStrategy::solve(
        const Position& target, const JointAngles& current) const {
    // ── Prepare input tensor (1 × 3) ──────────────────────────────────
    std::array<float, 3> in = {
        static_cast<float>(target.x()),
        static_cast<float>(target.y()),
        static_cast<float>(target.z())};
    std::array<int64_t, 2> shape = {1, 3};

    auto mem  = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    auto tens = Ort::Value::CreateTensor<float>(
                    mem, in.data(), in.size(), shape.data(), shape.size());

    // ── Run inference ─────────────────────────────────────────────────
    auto out = session_->Run(Ort::RunOptions{nullptr},
                             input_names_.data(), &tens, 1,
                             output_names_.data(), output_names_.size());

    float* od = out[0].GetTensorMutableData<float>();
    JointAngles predicted(od[0], od[1], od[2]);

    // ── Validate with FK ──────────────────────────────────────────────
    Position fk  = arm_.forwardKinematics(predicted);
    double   err = (fk - target).norm();

    if (err < fallback_tolerance_ && arm_.isWithinJointLimits(predicted))
        return IKSolution{predicted, err, true};

    // ML prediction too poor → analytical fallback.
    return analytical_fallback_.solveBest(target, current);
}

// ═══════════════════════════════════════════════════════════════════════════════
//  Build without ONNX Runtime (fallback to analytical)
// ═══════════════════════════════════════════════════════════════════════════════
#else

MLIKStrategy::MLIKStrategy(const RobotArm& arm, const std::string& /*model_path*/)
    : arm_(arm), analytical_fallback_(arm) {
    std::cerr << "[WARN] ONNX Runtime not available — ML solver uses "
                 "analytical fallback.\n";
}

MLIKStrategy::~MLIKStrategy() = default;

std::optional<IKSolution> MLIKStrategy::solve(
        const Position& target, const JointAngles& current) const {
    return analytical_fallback_.solveBest(target, current);
}

#endif  // USE_ONNXRUNTIME

}  // namespace roboarm
