#include "algorithms/uct/q4uct_decision_node.h"

#include <cmath>

using namespace std;

namespace mcts {
    /**
     * Construct modified-UCT Decision node.
     */
    Q4UctDNode::Q4UctDNode(
        shared_ptr<Q4UctManager> mcts_manager,
        shared_ptr<const State> state,
        int decision_depth,
        int decision_timestep,
        shared_ptr<const Q4UctCNode> parent) :
            UctDNode(mcts_manager, state, decision_depth, decision_timestep, parent)
    {
    }

    /**
     * Computes the modified exploration term:
     *      c1 * (N(s)^(1/4) / N(s,a)^(1/2)) + c2 / N(s,a)
     */
    double Q4UctDNode::compute_ucb_term(int num_visits, int child_visits) const {
        shared_ptr<Q4UctManager> manager = static_pointer_cast<Q4UctManager>(mcts_manager);
        double num_visits_d = (num_visits > 0) ? (double)num_visits : 1.0;
        double child_visits_d = (child_visits > 0) ? (double)child_visits : 1.0;
        return manager->c1 * (pow(num_visits_d, 0.25) / sqrt(child_visits_d))
            + manager->c2 / child_visits_d;
    }

    /**
     * Make a new Q4UctCNode on the heap, with correct arguments for a child node.
     */
    shared_ptr<Q4UctCNode> Q4UctDNode::create_child_node_helper(shared_ptr<const Action> action) const {
        return make_shared<Q4UctCNode>(
            static_pointer_cast<Q4UctManager>(mcts_manager),
            state,
            action,
            decision_depth,
            decision_timestep,
            static_pointer_cast<const Q4UctDNode>(shared_from_this()));
    }

    /**
     * Make create_child functions make a Q4Uct child rather than a UctCNode or MctsCNode.
     */
    shared_ptr<MctsCNode> Q4UctDNode::create_child_node_helper_itfc(shared_ptr<const Action> action) const {
        shared_ptr<Q4UctCNode> child_node = create_child_node_helper(action);
        return static_pointer_cast<MctsCNode>(child_node);
    }
}
