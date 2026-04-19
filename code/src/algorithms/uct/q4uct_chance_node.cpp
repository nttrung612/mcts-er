#include "algorithms/uct/q4uct_chance_node.h"

using namespace std;

namespace mcts {
    /**
     * Construct modified-UCT Chance node.
     */
    Q4UctCNode::Q4UctCNode(
        shared_ptr<Q4UctManager> mcts_manager,
        shared_ptr<const State> state,
        shared_ptr<const Action> action,
        int decision_depth,
        int decision_timestep,
        shared_ptr<const Q4UctDNode> parent) :
            UctCNode(mcts_manager, state, action, decision_depth, decision_timestep, parent)
    {
    }

    /**
     * Make a new Q4UctDNode on the heap, with correct arguments for a child node.
     */
    shared_ptr<Q4UctDNode> Q4UctCNode::create_child_node_helper(shared_ptr<const State> observation) const {
        shared_ptr<const State> next_state = static_pointer_cast<const State>(observation);
        return make_shared<Q4UctDNode>(
            static_pointer_cast<Q4UctManager>(mcts_manager),
            next_state,
            decision_depth+1,
            decision_timestep+1,
            static_pointer_cast<const Q4UctCNode>(shared_from_this()));
    }

    /**
     * Make create_child functions make a Q4Uct child rather than a UctDNode or MctsDNode.
     */
    shared_ptr<MctsDNode> Q4UctCNode::create_child_node_helper_itfc(
        shared_ptr<const Observation> observation, shared_ptr<const State> next_state) const
    {
        shared_ptr<const State> obsv_itfc = static_pointer_cast<const State>(observation);
        shared_ptr<Q4UctDNode> child_node = create_child_node_helper(obsv_itfc);
        return static_pointer_cast<MctsDNode>(child_node);
    }
}
