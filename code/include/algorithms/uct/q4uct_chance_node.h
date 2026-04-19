#pragma once

#include "algorithms/uct/q4uct_decision_node.h"
#include "algorithms/uct/q4uct_manager.h"
#include "algorithms/uct/uct_chance_node.h"

#include <memory>

namespace mcts {
    // forward declare corresponding Q4UctDNode class
    class Q4UctDNode;

    /**
     * UCT-style chance node that creates Q4Uct decision children.
     */
    class Q4UctCNode : public UctCNode {
        friend Q4UctDNode;

        public:
            Q4UctCNode(
                std::shared_ptr<Q4UctManager> mcts_manager,
                std::shared_ptr<const State> state,
                std::shared_ptr<const Action> action,
                int decision_depth,
                int decision_timestep,
                std::shared_ptr<const Q4UctDNode> parent=nullptr);

            virtual ~Q4UctCNode() = default;

        protected:
            /**
             * Helper to make a Q4UctDNode child object.
             */
            std::shared_ptr<Q4UctDNode> create_child_node_helper(std::shared_ptr<const State> observation) const;

        public:
            /**
             * Override create_child_node_helper_itfc, so that the MctsCNode create_child_node_itfc function can
             * create the correct Q4UctDNode using the above version of create_child_node.
             */
            virtual std::shared_ptr<MctsDNode> create_child_node_helper_itfc(
                std::shared_ptr<const Observation> observation, std::shared_ptr<const State> next_state=nullptr) const;
    };
}
