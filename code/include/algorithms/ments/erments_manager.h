#pragma once

#include "algorithms/ments/ments_manager.h"

namespace mcts {
    struct ERMentsManagerArgs : public MentsManagerArgs {
        static constexpr double c_default = 1.0;

        double c;

        ERMentsManagerArgs(std::shared_ptr<MctsEnv> mcts_env) :
            MentsManagerArgs(mcts_env),
            c(c_default) {}

        virtual ~ERMentsManagerArgs() = default;
    };

    class ERMentsManager : public MentsManager {
        public:
            double c;

            ERMentsManager(const ERMentsManagerArgs& args) :
                MentsManager(args),
                c(args.c) {}
    };
}
