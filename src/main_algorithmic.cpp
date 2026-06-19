// ─── Algorithmic Solution Demo & Benchmark ────────────────────────────────────
// Demonstrates: IK solving, smooth trajectories, obstacle avoidance,
//               edge-case handling, and real-time performance benchmarks.

#include "robot_arm.h"
#include "ik_solver.h"
#include "motion_planner.h"
#include "obstacle.h"
#include "controller.h"

#include <iostream>
#include <fstream>
#include <iomanip>
#include <chrono>
#include <random>
#include <vector>
#include <algorithm>
#include <filesystem>

using namespace roboarm;

// ─── Helpers ──────────────────────────────────────────────────────────────────

static void line(char c = '=', int n = 78) {
    std::cout << std::string(n, c) << "\n";
}
static void header(const std::string& title) {
    line(); std::cout << "  " << title << "\n"; line();
}

static void saveTrajectoryCSV(const Trajectory& traj,
                               const std::string& path) {
    std::ofstream f(path);
    f << "time,theta1,theta2,theta3,x,y,z,vel1,vel2,vel3,acc1,acc2,acc3\n";
    for (const auto& p : traj)
        f << std::fixed << std::setprecision(6)
          << p.time          << ',' << p.angles[0] << ',' << p.angles[1]
          << ',' << p.angles[2] << ',' << p.position[0] << ','
          << p.position[1]   << ',' << p.position[2] << ','
          << p.velocities[0] << ',' << p.velocities[1] << ','
          << p.velocities[2] << ',' << p.accelerations[0] << ','
          << p.accelerations[1] << ',' << p.accelerations[2] << '\n';
}

// ─── Main ─────────────────────────────────────────────────────────────────────

int main() {
    std::cout << std::fixed << std::setprecision(6);
    std::filesystem::create_directories("output");

    RobotArm arm;
    auto strategy = std::make_shared<AnalyticalIKStrategy>(arm);
    Controller ctrl(arm, strategy);

    header("3-DOF ROBOTIC ARM — ALGORITHMIC SOLUTION");

    // ================================================================
    //  1. Inverse-Kinematics Demonstrations
    // ================================================================
    header("Part 1: Inverse Kinematics");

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

    std::ofstream summary("output/algorithmic_summary.csv");
    summary << "target_x,target_y,target_z,result_x,result_y,result_z,"
               "pos_error,ik_time_ms,plan_time_ms,total_time_ms,"
               "success,description\n";

    for (size_t i = 0; i < targets.size(); ++i) {
        const auto& [pos, desc] = targets[i];
        std::cout << "\n  Target: (" << pos.transpose() << ")  —  " << desc << "\n";

        auto res = ctrl.moveToTarget(pos);

        std::cout << "    Status       : " << res.message          << "\n"
                  << "    IK time      : " << res.ik_solve_time_ms << " ms\n"
                  << "    Plan time    : " << res.planning_time_ms << " ms\n"
                  << "    Total time   : " << res.total_time_ms    << " ms\n";

        Position rp = Position::Zero();
        if (res.success) {
            rp = res.trajectory.back().position;
            std::cout << "    Final pos    : (" << rp.transpose() << ")\n"
                      << "    Pos error    : " << res.final_position_error << " m\n"
                      << "    Traj points  : " << res.trajectory.size()    << "\n";
            saveTrajectoryCSV(res.trajectory,
                              "output/algo_traj_" + std::to_string(i) + ".csv");
        }

        summary << pos.x() << ',' << pos.y() << ',' << pos.z() << ','
                << rp.x()  << ',' << rp.y()  << ',' << rp.z()  << ','
                << res.final_position_error   << ','
                << res.ik_solve_time_ms       << ','
                << res.planning_time_ms       << ','
                << res.total_time_ms          << ','
                << (res.success ? "true" : "false") << ','
                << desc << '\n';
    }

    // ================================================================
    //  2. Obstacle Avoidance
    // ================================================================
    header("Part 2: Obstacle Avoidance");

    ctrl.setCurrentJoints(JointAngles::Zero());

    ObstacleChecker oc;
    oc.addObstacle(SphereObstacle{Position(0.15, 0.0, 0.40), 0.05, "Sphere1"});
    oc.addObstacle(BoxObstacle{Position(0.10, -0.05, 0.30),
                               Position(0.20, 0.05, 0.35), "Box1"});
    ctrl.setObstacles(oc);

    std::cout << "  Obstacles:\n"
              << "    Sphere (0.15, 0, 0.40) r=0.05\n"
              << "    Box    (0.10,-0.05,0.30)→(0.20,0.05,0.35)\n";

    Position obs_tgt(0.25, 0.0, 0.45);
    std::cout << "\n  Target with obstacles: (" << obs_tgt.transpose() << ")\n";
    auto obs_res = ctrl.moveToTarget(obs_tgt);
    std::cout << "    Status     : " << obs_res.message          << "\n"
              << "    Total time : " << obs_res.total_time_ms    << " ms\n";
    if (obs_res.success) {
        std::cout << "    Pos error  : " << obs_res.final_position_error << " m\n"
                  << "    Traj points: " << obs_res.trajectory.size()    << "\n";
        saveTrajectoryCSV(obs_res.trajectory, "output/algo_obstacle_traj.csv");
    }

    // Save obstacle definitions for the visualiser.
    {
        std::ofstream of("output/obstacles.csv");
        of << "type,cx,cy,cz,param1,param2,param3,name\n";
        of << "sphere,0.15,0,0.40,0.05,0,0,Sphere1\n";
        of << "box,0.10,-0.05,0.30,0.20,0.05,0.35,Box1\n";
    }

    // ================================================================
    //  3. Performance Benchmark
    // ================================================================
    header("Part 3: Benchmark — 1 000 random IK solves");

    IKSolver ik(arm);
    std::mt19937 rng(42);
    std::uniform_real_distribution<double> ang(-M_PI, M_PI);

    constexpr int N = 1000;
    int    ok = 0;
    double sum_t = 0, max_t = 0, sum_e = 0, max_e = 0;
    std::vector<double> times;
    times.reserve(N);

    for (int i = 0; i < N; ++i) {
        JointAngles rj(ang(rng), ang(rng), ang(rng));
        Position tgt = arm.forwardKinematics(rj);

        auto t0  = std::chrono::high_resolution_clock::now();
        auto sol = ik.solveBest(tgt);
        auto t1  = std::chrono::high_resolution_clock::now();

        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        times.push_back(ms);
        sum_t += ms;
        max_t  = std::max(max_t, ms);

        if (sol) { ++ok; sum_e += sol->position_error; max_e = std::max(max_e, sol->position_error); }
    }

    std::sort(times.begin(), times.end());
    double p95 = times[static_cast<size_t>(0.95 * N)];
    double p99 = times[static_cast<size_t>(0.99 * N)];

    std::cout << "  Success rate : " << ok << "/" << N
              << " (" << 100.0 * ok / N << "%)\n"
              << "  Mean IK time : " << sum_t / N      << " ms\n"
              << "  P95  IK time : " << p95            << " ms\n"
              << "  P99  IK time : " << p99            << " ms\n"
              << "  Max  IK time : " << max_t          << " ms\n"
              << "  Mean pos err : " << (ok ? sum_e/ok : 0.0) << " m\n"
              << "  Max  pos err : " << max_e          << " m\n";

    // Save benchmark CSV.
    {
        std::ofstream bf("output/algorithmic_benchmark.csv");
        bf << "metric,value\n"
           << "success_rate,"   << 100.0*ok/N          << '\n'
           << "mean_ik_time_ms," << sum_t/N            << '\n'
           << "p95_ik_time_ms,"  << p95                << '\n'
           << "p99_ik_time_ms,"  << p99                << '\n'
           << "max_ik_time_ms,"  << max_t              << '\n'
           << "mean_pos_error,"  << (ok ? sum_e/ok : 0) << '\n'
           << "max_pos_error,"   << max_e              << '\n';
    }

    // Save per-solve timing for histogram.
    {
        std::ofstream tf("output/algorithmic_ik_times.csv");
        tf << "ik_time_ms\n";
        for (double t : times) tf << t << '\n';
    }

    header("COMPLETE — results in output/");
    return 0;
}
