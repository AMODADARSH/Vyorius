// ─── ML Solution Demo & Benchmark ─────────────────────────────────────────────
// Loads an ONNX model, runs the same test targets as the algorithmic demo,
// benchmarks ML vs analytical IK, and saves comparison CSVs.

#include "robot_arm.h"
#include "ik_solver.h"
#include "motion_planner.h"
#include "obstacle.h"
#include "controller.h"
#include "ml_ik_solver.h"

#include <iostream>
#include <fstream>
#include <iomanip>
#include <chrono>
#include <random>
#include <vector>
#include <algorithm>
#include <filesystem>

using namespace roboarm;

static void line(char c = '=', int n = 78) {
    std::cout << std::string(n, c) << "\n";
}
static void header(const std::string& t) { line(); std::cout << "  " << t << "\n"; line(); }

static void saveTrajectoryCSV(const Trajectory& traj, const std::string& path) {
    std::ofstream f(path);
    f << "time,theta1,theta2,theta3,x,y,z,vel1,vel2,vel3,acc1,acc2,acc3\n";
    for (const auto& p : traj)
        f << std::fixed << std::setprecision(6)
          << p.time << ',' << p.angles[0] << ',' << p.angles[1] << ','
          << p.angles[2] << ',' << p.position[0] << ',' << p.position[1]
          << ',' << p.position[2] << ',' << p.velocities[0] << ','
          << p.velocities[1] << ',' << p.velocities[2] << ','
          << p.accelerations[0] << ',' << p.accelerations[1] << ','
          << p.accelerations[2] << '\n';
}

int main(int argc, char* argv[]) {
    std::cout << std::fixed << std::setprecision(6);
    std::filesystem::create_directories("output");

    std::string model_path = "models/ik_model.onnx";
    if (argc > 1) model_path = argv[1];

    RobotArm arm;

    // ── Strategies ──────────────────────────────────────────────────────
    auto ml_strategy   = std::make_shared<MLIKStrategy>(arm, model_path);
    auto algo_strategy = std::make_shared<AnalyticalIKStrategy>(arm);

    Controller ml_ctrl(arm, ml_strategy);
    Controller algo_ctrl(arm, algo_strategy);

    header("3-DOF ROBOTIC ARM — ML SOLUTION  (ONNX)");

    // ================================================================
    //  1. Same test targets — ML solver
    // ================================================================
    header("Part 1: ML IK — Same Test Targets");

    struct Target { Position pos; std::string desc; };
    std::vector<Target> targets = {
        {{0.20,  0.10, 0.35}, "Standard reachable"},
        {{0.35,  0.00, 0.30}, "Near max reach"},
        {{0.10,  0.10, 0.15}, "Low position"},
        {{-0.20, 0.10, 0.40}, "Behind / left"},
        {{0.00,  0.00, 0.70}, "Directly above (singularity)"},
        {{0.30,  0.20, 0.35}, "Off-axis"},
        {{0.38,  0.00, 0.30}, "Near workspace boundary"},
        {{1.00,  0.00, 0.50}, "Unreachable"},
    };

    std::ofstream summary("output/ml_summary.csv");
    summary << "target_x,target_y,target_z,result_x,result_y,result_z,"
               "pos_error,ik_time_ms,plan_time_ms,total_time_ms,"
               "success,description\n";

    for (size_t i = 0; i < targets.size(); ++i) {
        const auto& [pos, desc] = targets[i];
        std::cout << "\n  Target: (" << pos.transpose() << ")  —  " << desc << "\n";

        auto res = ml_ctrl.moveToTarget(pos);
        std::cout << "    Status     : " << res.message          << "\n"
                  << "    IK time    : " << res.ik_solve_time_ms << " ms\n"
                  << "    Total time : " << res.total_time_ms    << " ms\n";

        Position rp = Position::Zero();
        if (res.success) {
            rp = res.trajectory.back().position;
            std::cout << "    Pos error  : " << res.final_position_error << " m\n";
            saveTrajectoryCSV(res.trajectory,
                              "output/ml_traj_" + std::to_string(i) + ".csv");
        }

        summary << pos.x() << ',' << pos.y() << ',' << pos.z() << ','
                << rp.x()  << ',' << rp.y()  << ',' << rp.z()  << ','
                << res.final_position_error << ',' << res.ik_solve_time_ms << ','
                << res.planning_time_ms     << ',' << res.total_time_ms    << ','
                << (res.success ? "true" : "false") << ',' << desc << '\n';
    }

    // ================================================================
    //  2. Head-to-Head Benchmark
    // ================================================================
    header("Part 2: Benchmark — ML vs Analytical (1 000 solves)");

    IKSolver analytical_ik(arm);
    std::mt19937 rng(42);
    std::uniform_real_distribution<double> ang(-M_PI, M_PI);

    constexpr int N = 1000;
    struct Stats { int ok=0; double sum_t=0, max_t=0, sum_e=0, max_e=0;
                   std::vector<double> times; };
    Stats ml_s, algo_s;
    ml_s.times.reserve(N); algo_s.times.reserve(N);

    std::ofstream cmp("output/comparison_per_solve.csv");
    cmp << "target_x,target_y,target_z,algo_time_ms,algo_error,ml_time_ms,ml_error\n";

    for (int i = 0; i < N; ++i) {
        JointAngles rj(ang(rng), ang(rng), ang(rng));
        Position tgt = arm.forwardKinematics(rj);
        JointAngles cur = JointAngles::Zero();

        // ── Analytical ──
        auto a0 = std::chrono::high_resolution_clock::now();
        auto a_sol = analytical_ik.solveBest(tgt);
        auto a1 = std::chrono::high_resolution_clock::now();
        double a_ms = std::chrono::duration<double, std::milli>(a1 - a0).count();
        algo_s.times.push_back(a_ms); algo_s.sum_t += a_ms; algo_s.max_t = std::max(algo_s.max_t, a_ms);
        double a_err = 0;
        if (a_sol) { ++algo_s.ok; a_err = a_sol->position_error; algo_s.sum_e += a_err; algo_s.max_e = std::max(algo_s.max_e, a_err); }

        // ── ML ──
        auto m0 = std::chrono::high_resolution_clock::now();
        auto m_sol = ml_strategy->solve(tgt, cur);
        auto m1 = std::chrono::high_resolution_clock::now();
        double m_ms = std::chrono::duration<double, std::milli>(m1 - m0).count();
        ml_s.times.push_back(m_ms); ml_s.sum_t += m_ms; ml_s.max_t = std::max(ml_s.max_t, m_ms);
        double m_err = 0;
        if (m_sol) { ++ml_s.ok; m_err = m_sol->position_error; ml_s.sum_e += m_err; ml_s.max_e = std::max(ml_s.max_e, m_err); }

        cmp << tgt.x() << ',' << tgt.y() << ',' << tgt.z() << ','
            << a_ms << ',' << a_err << ',' << m_ms << ',' << m_err << '\n';
    }

    auto printStats = [&](const std::string& label, Stats& s) {
        std::sort(s.times.begin(), s.times.end());
        double p95 = s.times[static_cast<size_t>(0.95 * N)];
        std::cout << "  " << label << ":\n"
                  << "    Success     : " << s.ok << "/" << N << "\n"
                  << "    Mean time   : " << s.sum_t / N << " ms\n"
                  << "    P95  time   : " << p95 << " ms\n"
                  << "    Max  time   : " << s.max_t << " ms\n"
                  << "    Mean error  : " << (s.ok ? s.sum_e/s.ok : 0) << " m\n"
                  << "    Max  error  : " << s.max_e << " m\n\n";
    };
    printStats("Analytical", algo_s);
    printStats("ML (ONNX)",  ml_s);

    // Save benchmark CSVs.
    {
        std::ofstream bf("output/ml_benchmark.csv");
        bf << "metric,analytical,ml\n"
           << "success_rate,"   << 100.0*algo_s.ok/N  << ',' << 100.0*ml_s.ok/N  << '\n'
           << "mean_ik_time_ms," << algo_s.sum_t/N    << ',' << ml_s.sum_t/N     << '\n'
           << "max_ik_time_ms,"  << algo_s.max_t      << ',' << ml_s.max_t       << '\n'
           << "mean_pos_error,"  << (algo_s.ok ? algo_s.sum_e/algo_s.ok : 0)
           << ',' << (ml_s.ok ? ml_s.sum_e/ml_s.ok : 0) << '\n'
           << "max_pos_error,"   << algo_s.max_e      << ',' << ml_s.max_e       << '\n';
    }
    {
        std::ofstream tf("output/ml_ik_times.csv");
        tf << "ik_time_ms\n";
        for (double t : ml_s.times) tf << t << '\n';
    }

    header("COMPLETE — results in output/");
    return 0;
}
