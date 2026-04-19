#pragma once

#include "algorithms/uct/uct_manager.h"

namespace mcts {
    /**
     * Args object so that params can be set in a more named args way
     */
    struct Q4UctManagerArgs : public UctManagerArgs {
        static constexpr double c1_default = 1.0;
        static constexpr double c2_default = 1.0;

        double c1;
        double c2;

        Q4UctManagerArgs(std::shared_ptr<MctsEnv> mcts_env) :
            UctManagerArgs(mcts_env),
            c1(c1_default),
            c2(c2_default) {}

        virtual ~Q4UctManagerArgs() = default;
    };

    /**
     * A specific instance of MctsManager for the modified UCT algorithm.
     */
    class Q4UctManager : public UctManager {
        public:
            double c1;
            double c2;

            Q4UctManager(const Q4UctManagerArgs& args) :
                UctManager(args),
                c1(args.c1),
                c2(args.c2) {};
    };
}
