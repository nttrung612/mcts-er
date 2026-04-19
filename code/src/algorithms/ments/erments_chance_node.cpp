#include "algorithms/ments/erments_chance_node.h"

#include "algorithms/ments/erments_decision_node.h"

using namespace std;

namespace mcts {
    ERMentsCNode::ERMentsCNode(
        shared_ptr<ERMentsManager> mcts_manager,
        shared_ptr<const State> state,
        shared_ptr<const Action> action,
        int decision_depth,
        int decision_timestep,
        shared_ptr<const ERMentsDNode> parent) :
            MentsCNode(
                static_pointer_cast<MentsManager>(mcts_manager),
                state,
                action,
                decision_depth,
                decision_timestep,
                static_pointer_cast<const MentsDNode>(parent))
    {
    }

    shared_ptr<ERMentsDNode> ERMentsCNode::create_child_node_helper(
        shared_ptr<const State> observation, shared_ptr<const State> next_state) const
    {
        shared_ptr<const State> mdp_next_state = static_pointer_cast<const State>(observation);
        (void)next_state;
        return make_shared<ERMentsDNode>(
            static_pointer_cast<ERMentsManager>(mcts_manager),
            mdp_next_state,
            decision_depth + 1,
            decision_timestep + 1,
            static_pointer_cast<const ERMentsCNode>(shared_from_this()));
    }
}

namespace mcts {
    shared_ptr<ERMentsDNode> ERMentsCNode::create_child_node(
        shared_ptr<const State> observation, shared_ptr<const State> next_state)
    {
        shared_ptr<const Observation> obsv_itfc = static_pointer_cast<const Observation>(observation);
        shared_ptr<const State> next_state_itfc = static_pointer_cast<const State>(next_state);
        shared_ptr<MctsDNode> new_child = MctsCNode::create_child_node_itfc(obsv_itfc, next_state_itfc);
        return static_pointer_cast<ERMentsDNode>(new_child);
    }

    bool ERMentsCNode::has_child_node(shared_ptr<const State> observation) const {
        return MctsCNode::has_child_node_itfc(static_pointer_cast<const Observation>(observation));
    }

    shared_ptr<ERMentsDNode> ERMentsCNode::get_child_node(shared_ptr<const State> observation) const {
        shared_ptr<const Observation> obsv_itfc = static_pointer_cast<const Observation>(observation);
        shared_ptr<MctsDNode> new_child = MctsCNode::get_child_node_itfc(obsv_itfc);
        return static_pointer_cast<ERMentsDNode>(new_child);
    }

    shared_ptr<MctsDNode> ERMentsCNode::create_child_node_helper_itfc(
        shared_ptr<const Observation> observation, shared_ptr<const State> next_state) const
    {
        shared_ptr<const State> obsv_itfc = static_pointer_cast<const State>(observation);
        shared_ptr<const State> next_state_itfc = static_pointer_cast<const State>(next_state);
        shared_ptr<ERMentsDNode> child_node = create_child_node_helper(obsv_itfc, next_state_itfc);
        return static_pointer_cast<MctsDNode>(child_node);
    }
}
