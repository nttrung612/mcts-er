#pragma once

#include "algorithms/ments/erments_manager.h"
#include "algorithms/ments/ments_decision_node.h"

namespace mcts {
    class ERMentsCNode;

    class ERMentsDNode : public MentsDNode {
        friend ERMentsCNode;

        protected:
            virtual void compute_action_weights(
                ActionDistr& action_weights,
                double& sum_action_weights,
                double& normalisation_term,
                MctsEnvContext& context) const override;

        public:
            ERMentsDNode(
                std::shared_ptr<ERMentsManager> mcts_manager,
                std::shared_ptr<const State> state,
                int decision_depth,
                int decision_timestep,
                std::shared_ptr<const ERMentsCNode> parent=nullptr);

            virtual ~ERMentsDNode() = default;

            std::shared_ptr<ERMentsCNode> create_child_node(std::shared_ptr<const Action> action);
            bool has_child_node(std::shared_ptr<const Action> action) const;
            std::shared_ptr<ERMentsCNode> get_child_node(std::shared_ptr<const Action> action) const;

        protected:
            std::shared_ptr<ERMentsCNode> create_child_node_helper(std::shared_ptr<const Action> action) const;

        public:
            virtual std::shared_ptr<MctsCNode> create_child_node_helper_itfc(
                std::shared_ptr<const Action> action) const override;
    };
}
