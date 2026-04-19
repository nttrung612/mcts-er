#include "env/frozen_lake_env.h"

#include "algorithms/ments/erments_decision_node.h"
#include "algorithms/ments/erments_manager.h"
#include "algorithms/ments/ments_decision_node.h"
#include "algorithms/ments/ments_manager.h"

#include "mc_eval.h"
#include "mcts.h"
#include "mcts_env_context.h"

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

    static vector<string> frozenlake_map() {
        // return {
        //     "SFFF",
        //     "FHFH",
        //     "FFHH",
        //     "HFFG"
        // };
    //     return {
    //     "FHFFFH",   // hàng 0
    //     "HFFHFF",   // hàng 1
    //     "FFSFHF",   // hàng 2: S ở trung tâm (cột 2)
    //     "FFFFHG",   // hàng 3
    //     "FFHFHF",   // hàng 4
    //     "HFFFFF"    // hàng 5
    // };
    return {
        "FFFHFFF",  // hàng 0
        "HHFHFHH",  // hàng 1
        "HHFHFFF",  // hàng 2
        "HHFSFFF",  // hàng 3: S ở chính giữa (cột 3)
        "HFFFFHF",  // hàng 4
        "HFFHFHF",  // hàng 5
        "HFFFFFG"   // hàng 6
    };
    }

    static vector<Candidate> build_candidates() {
        vector<Candidate> cands;

        cands.push_back({"MENTS", [](auto env, auto init_state, int max_depth, int seed) {
            mcts::MentsManagerArgs args(env);
            args.max_depth = max_depth;
            args.mcts_mode = false;
            args.temp = 0.01;
            args.epsilon = 1.0;
            args.seed = seed;
            auto mgr = make_shared<mcts::MentsManager>(args);
            auto root = make_shared<mcts::MentsDNode>(mgr, init_state, 0, 0);
            return make_pair(static_pointer_cast<mcts::MctsManager>(mgr), static_pointer_cast<mcts::MctsDNode>(root));
        }});

        cands.push_back({"ERMENTS", [](auto env, auto init_state, int max_depth, int seed) {
            mcts::ERMentsManagerArgs args(env);
            args.max_depth = max_depth;
            args.mcts_mode = false;
            args.temp = 0.001;
            args.epsilon = 1.0;
            args.c = 0.01;
            args.seed = seed;
            auto mgr = make_shared<mcts::ERMentsManager>(args);
            auto root = make_shared<mcts::ERMentsDNode>(mgr, init_state, 0, 0);
            return make_pair(static_pointer_cast<mcts::MctsManager>(mgr), static_pointer_cast<mcts::MctsDNode>(root));
        }});

        return cands;
    }
}

int main(int argc, char** argv) {
    (void)argc; (void)argv;

    const int horizon = 30;
    const int eval_rollouts = 200;
    const int runs = 100;
    const int threads = 4;
    const int base_seed = 7878;
    const double gamma = 0.97;
    const double p = 0.7;

    vector<int> trial_counts;
    for (int i = 1; i <= 100; ++i) {
        trial_counts.push_back(i * 1000);
    }

    auto env = make_shared<mcts::exp::FrozenLakeEnv>(frozenlake_map(), horizon, gamma, p);
    auto init_state = env->get_initial_state_itfc();
    auto candidates = build_candidates();

    ofstream out("results_frozen_ments.csv", ios::out | ios::trunc);
    out << "env,algorithm,run,trial,mc_mean,mc_stddev\n";

    cout << "[exp] FrozenLake (MENTS/ERMENTS only), horizon=" << horizon
         << ", gamma=" << gamma << ", p=" << p << "\n";
    cout << "  Algorithms: " << candidates.size()
         << ", Runs: " << runs
         << ", Trial counts: " << trial_counts.size() << "\n";

    for (const auto& cand : candidates) {
        cout << "\nRunning " << cand.algo << "...\n";

        for (int run = 0; run < runs; ++run) {
            int seed = base_seed + 1000 * run + (int)hash<string>{}(cand.algo) % 997;

            auto [mgr, root] = cand.make(env, init_state, horizon, seed);
            auto pool = make_unique<mcts::MctsPool>(mgr, root, threads);

            int trials_so_far = 0;
            for (int target_trials : trial_counts) {
                int trials_to_add = target_trials - trials_so_far;
                if (trials_to_add > 0) {
                    pool->run_trials(trials_to_add, numeric_limits<double>::max(), true);
                    trials_so_far = target_trials;
                }

                auto stats = evaluate_tree(env, root, horizon, eval_rollouts, threads, seed + 777);
                out << "frozenlake," << cand.algo << "," << run
                    << "," << target_trials << "," << stats.mean << "," << stats.stddev << "\n";
            }

            cout << "  " << cand.algo << " run " << (run + 1) << "/" << runs << " done\n";
        }
    }

    cout << "\nResults written to results_frozen_ments.csv\n";
    return 0;
}
