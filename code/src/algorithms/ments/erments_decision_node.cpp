#include "algorithms/ments/erments_decision_node.h"

#include "algorithms/ments/erments_chance_node.h"

#include <cmath>
#include <limits>

using namespace std;

namespace mcts {
    ERMentsDNode::ERMentsDNode(
        shared_ptr<ERMentsManager> mcts_manager,
        shared_ptr<const State> state,
        int decision_depth,
        int decision_timestep,
        shared_ptr<const ERMentsCNode> parent) :
            MentsDNode(
                static_pointer_cast<MentsManager>(mcts_manager),
                state,
                decision_depth,
                decision_timestep,
                static_pointer_cast<const MentsCNode>(parent))
    {
    }

    void ERMentsDNode::compute_action_weights(
        ActionDistr& action_weights,
        double& sum_action_weights,
        double& normalisation_term,
        MctsEnvContext& context) const
    {
        (void)context;

        shared_ptr<ERMentsManager> manager = static_pointer_cast<ERMentsManager>(mcts_manager);
        double opp_coeff = is_opponent() ? -1.0 : 1.0;
        double temp = get_temp();

        normalisation_term = numeric_limits<double>::lowest();
        for (shared_ptr<const Action> action : *actions) {
            double soft_q_value = get_soft_q_value(action, opp_coeff);
            double child_visits_d = 1.0;
            if (has_child_node(action)) {
                int child_visits = get_child_node(action)->num_visits;
                if (child_visits > 0) child_visits_d = static_cast<double>(child_visits);
            }

            double q_value_over_temp = (soft_q_value + manager->c / child_visits_d) / temp;
            if (normalisation_term < q_value_over_temp) {
                normalisation_term = q_value_over_temp;
            }
        }

        sum_action_weights = 0.0;
        for (shared_ptr<const Action> action : *actions) {
            double soft_q_value = get_soft_q_value(action, opp_coeff);
            double child_visits_d = 1.0;
            if (has_child_node(action)) {
                int child_visits = get_child_node(action)->num_visits;
                if (child_visits > 0) child_visits_d = static_cast<double>(child_visits);
            }

            double action_weight = exp(((soft_q_value + manager->c / child_visits_d) / temp) - normalisation_term);
            action_weights[action] = action_weight;
            sum_action_weights += action_weight;
        }
    }

    shared_ptr<ERMentsCNode> ERMentsDNode::create_child_node_helper(shared_ptr<const Action> action) const {
        return make_shared<ERMentsCNode>(
            static_pointer_cast<ERMentsManager>(mcts_manager),
            state,
            action,
            decision_depth,
            decision_timestep,
            static_pointer_cast<const ERMentsDNode>(shared_from_this()));
    }
}

namespace mcts {
    shared_ptr<ERMentsCNode> ERMentsDNode::create_child_node(shared_ptr<const Action> action) {
        shared_ptr<const Action> act_itfc = static_pointer_cast<const Action>(action);
        shared_ptr<MctsCNode> new_child = MctsDNode::create_child_node_itfc(act_itfc);
        return static_pointer_cast<ERMentsCNode>(new_child);
    }

    bool ERMentsDNode::has_child_node(shared_ptr<const Action> action) const {
        return MctsDNode::has_child_node_itfc(static_pointer_cast<const Action>(action));
    }

    shared_ptr<ERMentsCNode> ERMentsDNode::get_child_node(shared_ptr<const Action> action) const {
        shared_ptr<const Action> act_itfc = static_pointer_cast<const Action>(action);
        shared_ptr<MctsCNode> new_child = MctsDNode::get_child_node_itfc(act_itfc);
        return static_pointer_cast<ERMentsCNode>(new_child);
    }

    shared_ptr<MctsCNode> ERMentsDNode::create_child_node_helper_itfc(shared_ptr<const Action> action) const {
        shared_ptr<const Action> act_itfc = static_pointer_cast<const Action>(action);
        shared_ptr<ERMentsCNode> child_node = create_child_node_helper(act_itfc);
        return static_pointer_cast<MctsCNode>(child_node);
    }
}
