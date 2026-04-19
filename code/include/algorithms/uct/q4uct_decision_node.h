#pragma once

#include "algorithms/uct/q4uct_chance_node.h"
#include "algorithms/uct/q4uct_manager.h"
#include "algorithms/uct/uct_decision_node.h"

#include <memory>

namespace mcts {
    // forward declare corresponding Q4UctCNode class
    class Q4UctCNode;

    /**
     * UCT-style decision node with a modified exploration term.
     */
    class Q4UctDNode : public UctDNode {
        friend Q4UctCNode;

        public:
            /**
             * Constructor
             */
            Q4UctDNode(
                std::shared_ptr<Q4UctManager> mcts_manager,
                std::shared_ptr<const State> state,
                int decision_depth,
                int decision_timestep,
                std::shared_ptr<const Q4UctCNode> parent=nullptr);

            virtual ~Q4UctDNode() = default;

        protected:
            /**
             * Implements the updated form of the exploration term.
             */
            virtual double compute_ucb_term(int num_visits, int child_visits) const;

            /**
             * Helper to make a Q4UctCNode child object.
             */
            std::shared_ptr<Q4UctCNode> create_child_node_helper(std::shared_ptr<const Action> action) const;

        public:
            /**
             * Override create_child_node_helper_itfc, so that the MctsDNode create_child_node_itfc function can
             * create the correct Q4UctCNode using the above version of create_child_node.
             */
            virtual std::shared_ptr<MctsCNode> create_child_node_helper_itfc(
                std::shared_ptr<const Action> action) const;
    };
}
