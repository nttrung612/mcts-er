#pragma once

#include "algorithms/ments/erments_manager.h"
#include "algorithms/ments/ments_chance_node.h"

namespace mcts {
    class ERMentsDNode;

    class ERMentsCNode : public MentsCNode {
        friend ERMentsDNode;

        public:
            ERMentsCNode(
                std::shared_ptr<ERMentsManager> mcts_manager,
                std::shared_ptr<const State> state,
                std::shared_ptr<const Action> action,
                int decision_depth,
                int decision_timestep,
                std::shared_ptr<const ERMentsDNode> parent=nullptr);

            virtual ~ERMentsCNode() = default;

            std::shared_ptr<ERMentsDNode> create_child_node(
                std::shared_ptr<const State> observation, std::shared_ptr<const State> next_state=nullptr);
            bool has_child_node(std::shared_ptr<const State> observation) const;
            std::shared_ptr<ERMentsDNode> get_child_node(std::shared_ptr<const State> observation) const;

        protected:
            std::shared_ptr<ERMentsDNode> create_child_node_helper(
                std::shared_ptr<const State> observation, std::shared_ptr<const State> next_state=nullptr) const;

        public:
            virtual std::shared_ptr<MctsDNode> create_child_node_helper_itfc(
                std::shared_ptr<const Observation> observation,
                std::shared_ptr<const State> next_state=nullptr) const override;
    };
}
