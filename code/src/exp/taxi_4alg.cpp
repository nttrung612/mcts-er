#include "env/taxi_env.h"

#include "algorithms/ments/erments_decision_node.h"
#include "algorithms/ments/erments_manager.h"
#include "algorithms/ments/ments_decision_node.h"
#include "algorithms/ments/ments_manager.h"
#include "algorithms/uct/q4uct_decision_node.h"
#include "algorithms/uct/q4uct_manager.h"
#include "algorithms/uct/uct_decision_node.h"
#include "algorithms/uct/uct_manager.h"

#include "mc_eval.h"
#include "mcts.h"

#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

using namespace std;

namespace {
    struct Candidate {
        string algo;
        string config;
        function<pair<shared_ptr<mcts::MctsManager>, shared_ptr<mcts::MctsDNode>>(
            shared_ptr<mcts::MctsEnv> env,
            shared_ptr<const mcts::State> init_state,
            int max_depth,
            int seed)> make;
    };

    struct EvalStats {
        double mean;
        double stddev;
    };

    struct TuneSettings {
        int horizon = 20;
        int total_trials = 30000;
        int eval_rollouts = 200;
        int runs = 50;
        int threads = 4;
        int base_seed = 4242;
        int initial_state = 2;
        bool is_raining = true;
        string output_csv = "tune_taxi_4alg.csv";
    };

    struct RunSettings {
        int horizon = 20;
        int eval_rollouts = 200;
        int runs = 100;
        int threads = 4;
        int base_seed = 4242;
        int initial_state = 2;
        bool is_raining = true;
        int max_trials = 30000;
        int trial_step = 1000;
        string output_csv = "results_taxi_4alg.csv";
    };

    static EvalStats evaluate_tree(
        shared_ptr<const mcts::MctsEnv> env,
        shared_ptr<const mcts::MctsDNode> root,
        int horizon,
        int rollouts,
        int threads,
        int seed)
    {
        mcts::RandManager eval_rng(seed);
        mcts::EvalPolicy policy(root, env, eval_rng);
        mcts::MCEvaluator evaluator(env, policy, horizon, eval_rng);
        evaluator.run_rollouts(rollouts, threads);
        return {evaluator.get_mean_return(), evaluator.get_stddev_return()};
    }

    static vector<Candidate> build_tune_candidates() {
        vector<Candidate> cands;

        for (double c : {0.05,0.1, 0.5,1.0,1.5}) {
            for (double eps : {0.0}) {
                string cfg = "c=" + to_string(c) + ",eps=" + to_string(eps);
                cands.push_back({"UCT", cfg, [c, eps](auto env, auto init_state, int max_depth, int seed) {
                    mcts::UctManagerArgs args(env);
                    args.max_depth = max_depth;
                    args.mcts_mode = false;
                    args.c = c;
                    args.epsilon_exploration = eps;
                    args.seed = seed;
                    auto mgr = make_shared<mcts::UctManager>(args);
                    auto root = make_shared<mcts::UctDNode>(mgr, init_state, 0, 0);
                    return make_pair(static_pointer_cast<mcts::MctsManager>(mgr), static_pointer_cast<mcts::MctsDNode>(root));
                }});
            }
        }

        for (double c1 : {0.05,0.1, 0.5,1.0,1.5}) {
            for (double c2 : {0.1, 1.0,2.0,3.0,4.0, 5.0,6.0}) {
                string cfg = "c1=" + to_string(c1) + ",c2=" + to_string(c2) + ",eps=0.100000";
                cands.push_back({"Q4UCT", cfg, [c1, c2](auto env, auto init_state, int max_depth, int seed) {
                    mcts::Q4UctManagerArgs args(env);
                    args.max_depth = max_depth;
                    args.mcts_mode = false;
                    args.c1 = c1;
                    args.c2 = c2;
                    args.epsilon_exploration = 0.0;
                    args.seed = seed;
                    auto mgr = make_shared<mcts::Q4UctManager>(args);
                    auto root = make_shared<mcts::Q4UctDNode>(mgr, init_state, 0, 0);
                    return make_pair(static_pointer_cast<mcts::MctsManager>(mgr), static_pointer_cast<mcts::MctsDNode>(root));
                }});
            }
        }

        for (double temp : {0.1, 1.0, 2.0, 3.0, 5.0, 10.0}) {
            for (double eps : {1.0}) {
                string cfg = "temp=" + to_string(temp) + ",eps=" + to_string(eps);
                cands.push_back({"MENTS", cfg, [temp, eps](auto env, auto init_state, int max_depth, int seed) {
                    mcts::MentsManagerArgs args(env);
                    args.max_depth = max_depth;
                    args.mcts_mode = false;
                    args.temp = temp;
                    args.epsilon = eps;
                    args.seed = seed;
                    auto mgr = make_shared<mcts::MentsManager>(args);
                    auto root = make_shared<mcts::MentsDNode>(mgr, init_state, 0, 0);
                    return make_pair(static_pointer_cast<mcts::MctsManager>(mgr), static_pointer_cast<mcts::MctsDNode>(root));
                }});
            }
        }

        for (double temp : {0.1, 1.0, 2.0, 3.0, 5.0, 10.0}) {
            for (double eps : {1.0}) {
                for (double c : {0.1, 1.0,2.0,3.0,4.0, 5.0,6.0}) {
                    string cfg = "temp=" + to_string(temp) + ",eps=" + to_string(eps) + ",c=" + to_string(c);
                    cands.push_back({"ERMENTS", cfg, [temp, eps, c](auto env, auto init_state, int max_depth, int seed) {
                        mcts::ERMentsManagerArgs args(env);
                        args.max_depth = max_depth;
                        args.mcts_mode = false;
                        args.temp = temp;
                        args.epsilon = eps;
                        args.c = c;
                        args.seed = seed;
                        auto mgr = make_shared<mcts::ERMentsManager>(args);
                        auto root = make_shared<mcts::ERMentsDNode>(mgr, init_state, 0, 0);
                        return make_pair(static_pointer_cast<mcts::MctsManager>(mgr), static_pointer_cast<mcts::MctsDNode>(root));
                    }});
                }
            }
        }

        return cands;
    }

    static vector<Candidate> build_run_candidates() {
        vector<Candidate> cands;

        cands.push_back({"UCT", "c=5.000000,eps=0.100000", [](auto env, auto init_state, int max_depth, int seed) {
            mcts::UctManagerArgs args(env);
            args.max_depth = max_depth;
            args.mcts_mode = false;
            args.c = 1.0;
            args.epsilon_exploration = 0.1;
            args.seed = seed;
            auto mgr = make_shared<mcts::UctManager>(args);
            auto root = make_shared<mcts::UctDNode>(mgr, init_state, 0, 0);
            return make_pair(static_pointer_cast<mcts::MctsManager>(mgr), static_pointer_cast<mcts::MctsDNode>(root));
        }});

        cands.push_back({"Q4UCT", "c1=1.000000,c2=1.000000,eps=0.100000", [](auto env, auto init_state, int max_depth, int seed) {
            mcts::Q4UctManagerArgs args(env);
            args.max_depth = max_depth;
            args.mcts_mode = false;
            args.c1 = 1.5;
            args.c2 = 4.0;
            args.epsilon_exploration = 0.1;
            args.seed = seed;
            auto mgr = make_shared<mcts::Q4UctManager>(args);
            auto root = make_shared<mcts::Q4UctDNode>(mgr, init_state, 0, 0);
            return make_pair(static_pointer_cast<mcts::MctsManager>(mgr), static_pointer_cast<mcts::MctsDNode>(root));
        }});

        cands.push_back({"MENTS", "temp=0.100000,eps=0.750000", [](auto env, auto init_state, int max_depth, int seed) {
            mcts::MentsManagerArgs args(env);
            args.max_depth = max_depth;
            args.mcts_mode = false;
            args.temp = 0.1;
            args.epsilon = 1.0;
            args.seed = seed;
            auto mgr = make_shared<mcts::MentsManager>(args);
            auto root = make_shared<mcts::MentsDNode>(mgr, init_state, 0, 0);
            return make_pair(static_pointer_cast<mcts::MctsManager>(mgr), static_pointer_cast<mcts::MctsDNode>(root));
        }});

        cands.push_back({"ERMENTS", "temp=0.100000,eps=0.750000,c=1.000000", [](auto env, auto init_state, int max_depth, int seed) {
            mcts::ERMentsManagerArgs args(env);
            args.max_depth = max_depth;
            args.mcts_mode = false;
            args.temp = 0.1;
            args.epsilon = 1.0;
            args.c = 1.0;
            args.seed = seed;
            auto mgr = make_shared<mcts::ERMentsManager>(args);
            auto root = make_shared<mcts::ERMentsDNode>(mgr, init_state, 0, 0);
            return make_pair(static_pointer_cast<mcts::MctsManager>(mgr), static_pointer_cast<mcts::MctsDNode>(root));
        }});

        return cands;
    }

    static bool try_parse_int(const char* text, int& value) {
        try {
            value = stoi(text);
            return true;
        } catch (...) {
            return false;
        }
    }

    static bool try_parse_bool01(const char* text, bool& value) {
        int parsed = 0;
        if (!try_parse_int(text, parsed)) {
            return false;
        }
        if (parsed != 0 && parsed != 1) {
            return false;
        }
        value = (parsed == 1);
        return true;
    }

    static void print_usage(const char* prog) {
        cerr << "Usage:\n";
        cerr << "  " << prog << " tune [initial_state] [is_raining 0|1] [horizon] [total_trials] [runs] [eval_rollouts] [threads] [output_csv]\n";
        cerr << "  " << prog << " run  [initial_state] [is_raining 0|1] [horizon] [max_trials] [trial_step] [runs] [eval_rollouts] [threads] [output_csv]\n";
    }

    static bool parse_tune_settings(int argc, char** argv, TuneSettings& settings) {
        if (argc > 2 && !try_parse_int(argv[2], settings.initial_state)) return false;
        if (argc > 3 && !try_parse_bool01(argv[3], settings.is_raining)) return false;
        if (argc > 4 && !try_parse_int(argv[4], settings.horizon)) return false;
        if (argc > 5 && !try_parse_int(argv[5], settings.total_trials)) return false;
        if (argc > 6 && !try_parse_int(argv[6], settings.runs)) return false;
        if (argc > 7 && !try_parse_int(argv[7], settings.eval_rollouts)) return false;
        if (argc > 8 && !try_parse_int(argv[8], settings.threads)) return false;
        if (argc > 9) settings.output_csv = argv[9];
        return true;
    }

    static bool parse_run_settings(int argc, char** argv, RunSettings& settings) {
        if (argc > 2 && !try_parse_int(argv[2], settings.initial_state)) return false;
        if (argc > 3 && !try_parse_bool01(argv[3], settings.is_raining)) return false;
        if (argc > 4 && !try_parse_int(argv[4], settings.horizon)) return false;
        if (argc > 5 && !try_parse_int(argv[5], settings.max_trials)) return false;
        if (argc > 6 && !try_parse_int(argv[6], settings.trial_step)) return false;
        if (argc > 7 && !try_parse_int(argv[7], settings.runs)) return false;
        if (argc > 8 && !try_parse_int(argv[8], settings.eval_rollouts)) return false;
        if (argc > 9 && !try_parse_int(argv[9], settings.threads)) return false;
        if (argc > 10) settings.output_csv = argv[10];
        return true;
    }

    static int run_tune_mode(const TuneSettings& settings) {
        auto env = make_shared<mcts::exp::TaxiEnv>(settings.initial_state, settings.is_raining);
        auto init_state = env->get_initial_state_itfc();
        auto candidates = build_tune_candidates();

        ofstream out(settings.output_csv, ios::out | ios::trunc);
        out << "env,algorithm,config,run,mc_mean,mc_stddev\n";

        struct Aggregate {
            double sum = 0.0;
            int count = 0;
        };
        unordered_map<string, unordered_map<string, Aggregate>> agg;

        cout << "[tune] Taxi, horizon=" << settings.horizon
             << ", trials=" << settings.total_trials
             << ", init_state=" << settings.initial_state
             << ", raining=" << (settings.is_raining ? 1 : 0)
             << ", output=" << settings.output_csv << "\n";

        for (const auto& cand : candidates) {
            for (int run = 0; run < settings.runs; ++run) {
                int seed = settings.base_seed + 1000 * run
                    + static_cast<int>(hash<string>{}(cand.algo + cand.config) % 997);
                auto [mgr, root] = cand.make(env, init_state, settings.horizon, seed);
                auto pool = make_unique<mcts::MctsPool>(mgr, root, settings.threads);
                pool->run_trials(settings.total_trials, numeric_limits<double>::max(), true);

                auto stats = evaluate_tree(env, root, settings.horizon, settings.eval_rollouts, settings.threads, seed + 777);
                out << "taxi," << cand.algo << ",\"" << cand.config << "\"," << run
                    << "," << stats.mean << "," << stats.stddev << "\n";

                auto& aggregate = agg[cand.algo][cand.config];
                aggregate.sum += stats.mean;
                aggregate.count += 1;
            }

            cout << "  done " << cand.algo << " cfg=" << cand.config << "\n";
        }

        cout << "\nBest configs (avg over runs per config):\n";
        cout << fixed << setprecision(4);
        for (const auto& [algo, cfg_map] : agg) {
            double best_avg = -numeric_limits<double>::infinity();
            string best_cfg;
            for (const auto& [cfg, aggregate] : cfg_map) {
                double avg = aggregate.count > 0
                    ? aggregate.sum / aggregate.count
                    : -numeric_limits<double>::infinity();
                if (avg > best_avg) {
                    best_avg = avg;
                    best_cfg = cfg;
                }
            }
            cout << "  " << algo << " -> avg=" << best_avg << " cfg=" << best_cfg << "\n";
        }

        cout << "Results written to " << settings.output_csv << "\n";
        return 0;
    }

    static int run_curve_mode(const RunSettings& settings) {
        if (settings.trial_step <= 0 || settings.max_trials <= 0 || settings.trial_step > settings.max_trials) {
            cerr << "Invalid trial schedule. Expect 0 < trial_step <= max_trials.\n";
            return 1;
        }

        vector<int> trial_counts;
        for (int trial = settings.trial_step; trial <= settings.max_trials; trial += settings.trial_step) {
            trial_counts.push_back(trial);
        }

        auto env = make_shared<mcts::exp::TaxiEnv>(settings.initial_state, settings.is_raining);
        auto init_state = env->get_initial_state_itfc();
        auto candidates = build_run_candidates();

        ofstream out(settings.output_csv, ios::out | ios::trunc);
        out << "env,algorithm,config,run,trial,mc_mean,mc_stddev\n";

        cout << "[run] Taxi, horizon=" << settings.horizon
             << ", init_state=" << settings.initial_state
             << ", raining=" << (settings.is_raining ? 1 : 0)
             << ", output=" << settings.output_csv << "\n";
        cout << "  Algorithms: " << candidates.size()
             << ", Runs: " << settings.runs
             << ", Trial counts: " << trial_counts.size() << "\n";

        for (const auto& cand : candidates) {
            cout << "\nRunning " << cand.algo << "...\n";

            for (int run = 0; run < settings.runs; ++run) {
                int seed = settings.base_seed + 1000 * run
                    + static_cast<int>(hash<string>{}(cand.algo + cand.config) % 997);

                auto [mgr, root] = cand.make(env, init_state, settings.horizon, seed);
                auto pool = make_unique<mcts::MctsPool>(mgr, root, settings.threads);

                int trials_so_far = 0;
                for (int target_trials : trial_counts) {
                    int trials_to_add = target_trials - trials_so_far;
                    if (trials_to_add > 0) {
                        pool->run_trials(trials_to_add, numeric_limits<double>::max(), true);
                        trials_so_far = target_trials;
                    }

                    auto stats = evaluate_tree(env, root, settings.horizon, settings.eval_rollouts, settings.threads, seed + 777);
                    out << "taxi," << cand.algo << ",\"" << cand.config << "\"," << run
                        << "," << target_trials << "," << stats.mean << "," << stats.stddev << "\n";
                }

                cout << "  " << cand.algo << " run " << (run + 1) << "/" << settings.runs << " done\n";
            }
        }

        cout << "\nResults written to " << settings.output_csv << "\n";
        return 0;
    }
}

int main(int argc, char** argv) {
    if (argc < 2) {
        print_usage(argv[0]);
        return 1;
    }

    string mode = argv[1];
    if (mode == "tune") {
        TuneSettings settings;
        if (!parse_tune_settings(argc, argv, settings)) {
            print_usage(argv[0]);
            return 1;
        }
        return run_tune_mode(settings);
    }

    if (mode == "run") {
        RunSettings settings;
        if (!parse_run_settings(argc, argv, settings)) {
            print_usage(argv[0]);
            return 1;
        }
        return run_curve_mode(settings);
    }

    print_usage(argv[0]);
    return 1;
}
