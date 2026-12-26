from __future__ import annotations

import copy
from collections.abc import Iterator
from typing import TYPE_CHECKING, cast

import torch
from torch import Tensor, nn
from torch.amp.autocast_mode import is_autocast_available

from emperor.nn import Module
from emperor.sampler import SamplerConfig, SamplerModel

if TYPE_CHECKING:
    from emperor.neuron._terminal.routing_tree_topology import (
        RoutingTreeNodePlan,
        RoutingTreePlan,
    )


class RoutingTreeNode(Module):
    global_connection_indices: Tensor
    output_width: int

    def __init__(
        self,
        *,
        input_dim: int,
        plan: RoutingTreePlan,
        node_plan: RoutingTreeNodePlan,
        leaf_sampler_config: SamplerConfig,
        direction_sampler_config: SamplerConfig,
    ) -> None:
        super().__init__()
        self.input_dim: int = input_dim
        self.plan: RoutingTreePlan = plan
        self.node_plan: RoutingTreeNodePlan = node_plan
        self.leaf_sampler_config: SamplerConfig = leaf_sampler_config
        self.direction_sampler_config: SamplerConfig = direction_sampler_config
        self.is_leaf: bool = self.node_plan.is_leaf
        sampler_config = self.sampler_config_for_node(
            self.node_plan,
            self.plan,
            self.input_dim,
            self.leaf_sampler_config,
            self.direction_sampler_config,
        )
        if self.is_leaf:
            self.output_width = self.plan.leaf_top_k
            self.__initialize_global_connection_indices()
            self.branches = nn.ModuleList()
        else:
            self.branches = self.__build_branches()
            self.output_width = (
                self.plan.direction_top_k[self.node_plan.level]
                * self.__child_output_width()
            )
        self.sampler = cast(SamplerModel, sampler_config.build())

    @classmethod
    def sampler_config_for_node(
        cls,
        node: RoutingTreeNodePlan,
        plan: RoutingTreePlan,
        input_dim: int,
        leaf_sampler: SamplerConfig,
        direction_sampler: SamplerConfig,
    ) -> SamplerConfig:
        if node.is_leaf:
            template = leaf_sampler
            num_experts = len(node.connection_indices)
            top_k = plan.leaf_top_k
        else:
            template = direction_sampler
            num_experts = len(node.children)
            top_k = plan.direction_top_k[node.level]
        return cls.derive_sampler_config(
            template, input_dim=input_dim, num_experts=num_experts, top_k=top_k
        )

    @staticmethod
    def derive_sampler_config(
        template: SamplerConfig,
        *,
        input_dim: int,
        num_experts: int,
        top_k: int,
    ) -> SamplerConfig:
        derived_config = copy.deepcopy(template)
        derived_config.num_experts = num_experts
        derived_config.top_k = top_k
        if derived_config.num_topk_samples is not None:
            derived_config.num_topk_samples = min(
                derived_config.num_topk_samples,
                top_k,
            )

        if derived_config.router_config is None:
            raise ValueError(
                "Terminal routing trees require learned router_config values for "
                "both direction and connection sampler templates."
            )
        derived_config.router_config.input_dim = input_dim
        derived_config.router_config.num_experts = num_experts
        derived_config.router_config.noisy_topk_flag = derived_config.noisy_topk_flag
        return derived_config

    def __initialize_global_connection_indices(self) -> None:
        global_connection_indices = torch.tensor(
            self.node_plan.connection_indices,
            dtype=torch.long,
        )
        self.register_buffer(
            "global_connection_indices",
            global_connection_indices,
            persistent=False,
        )

    def __child_output_width(self) -> int:
        return cast(RoutingTreeNode, self.branches[0]).output_width

    def __build_branches(self) -> nn.ModuleList:
        return nn.ModuleList(
            RoutingTreeNode(
                input_dim=self.input_dim,
                plan=self.plan,
                node_plan=child_plan,
                leaf_sampler_config=self.leaf_sampler_config,
                direction_sampler_config=self.direction_sampler_config,
            )
            for child_plan in self.node_plan.children
        )

    def route(self, input_matrix: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        probabilities, selected_indices, _, auxiliary_loss = (
            self.sampler.sample_probabilities_and_indices(input_matrix)
        )
        probability_matrix = self.__ensure_matrix(probabilities)
        index_matrix = self.__resolve_index_matrix(
            selected_indices,
            batch_size=input_matrix.shape[0],
            num_experts=self.sampler.num_experts,
            device=input_matrix.device,
        )
        if self.is_leaf:
            global_indices = self.__select_global_connection_indices(index_matrix)
            return probability_matrix, global_indices, auxiliary_loss

        return self.__route_selected_children(
            input_matrix,
            probability_matrix,
            index_matrix,
            auxiliary_loss,
        )

    def __ensure_matrix(self, values: Tensor) -> Tensor:
        if values.dim() == 1:
            return values.unsqueeze(-1)
        return values

    def __resolve_index_matrix(
        self,
        indices: Tensor | None,
        *,
        batch_size: int,
        num_experts: int,
        device: torch.device,
    ) -> Tensor:
        if indices is not None:
            return self.__ensure_matrix(indices)
        all_connection_indices = torch.arange(
            num_experts,
            device=device,
            dtype=torch.long,
        )
        batched_connection_indices = all_connection_indices.expand(batch_size, -1)
        return batched_connection_indices

    def __select_global_connection_indices(self, index_matrix: Tensor) -> Tensor:
        device_aligned_global_indices = self.global_connection_indices.to(
            index_matrix.device
        )
        return device_aligned_global_indices[index_matrix]

    def __route_selected_children(
        self,
        input_matrix: Tensor,
        direction_probabilities: Tensor,
        selected_child_indices: Tensor,
        auxiliary_loss: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        batch_size, direction_count = selected_child_indices.shape
        child_indices = selected_child_indices.reshape(-1)
        direction_weights = direction_probabilities.reshape(-1)
        inputs, paths_per_row = self.__prepare_input_rows(input_matrix, direction_count)
        probability_paths, connection_paths = self.__initialize_route_paths(
            direction_weights, child_indices
        )

        for child, positions in self.__iter_selected_children(child_indices):
            rows = positions
            if paths_per_row > 1:
                rows = positions.div(paths_per_row, rounding_mode="floor")
            probabilities, connections, child_loss = child.route(
                inputs.index_select(0, rows)
            )
            weights = direction_weights.index_select(0, positions).unsqueeze(1)
            probability_paths = self.__write_joint_probabilities(
                probability_paths, positions, weights * probabilities
            )
            connection_paths.index_copy_(0, positions, connections)
            auxiliary_loss = auxiliary_loss + child_loss

        return (
            probability_paths.reshape(batch_size, self.output_width),
            connection_paths.reshape(batch_size, self.output_width),
            auxiliary_loss,
        )

    def __prepare_input_rows(
        self, input_matrix: Tensor, direction_count: int
    ) -> tuple[Tensor, int]:
        if direction_count == 1 or not (
            torch.is_grad_enabled() and input_matrix.requires_grad
        ):
            return input_matrix, direction_count

        # Backpropagate in the original direction order. Gathering repeated
        # inputs directly by branch would change the reduction order.
        expanded = input_matrix.unsqueeze(1).expand(-1, direction_count, -1)
        return expanded.reshape(-1, self.input_dim), 1

    def __initialize_route_paths(
        self,
        direction_probabilities: Tensor,
        selected_child_indices: Tensor,
    ) -> tuple[Tensor, Tensor]:
        selected_path_count = selected_child_indices.shape[0]
        child_output_width = self.__child_output_width()
        probability_paths = direction_probabilities.new_zeros(
            selected_path_count,
            child_output_width,
        )
        if selected_path_count == 0:
            probability_paths = probability_paths + direction_probabilities.sum() * 0
        connection_paths = selected_child_indices.new_zeros(
            selected_path_count,
            child_output_width,
        )
        return probability_paths, connection_paths

    def __iter_selected_children(
        self,
        selected_child_indices: Tensor,
    ) -> Iterator[tuple[RoutingTreeNode, Tensor]]:
        for child_index, child in enumerate(self.branches):
            selected_positions = torch.nonzero(
                selected_child_indices == child_index,
                as_tuple=False,
            ).flatten()
            if selected_positions.numel() > 0:
                yield cast(RoutingTreeNode, child), selected_positions

    @staticmethod
    def __write_joint_probabilities(
        probability_paths: Tensor,
        selected_positions: Tensor,
        joint_probabilities: Tensor,
    ) -> Tensor:
        # Each branch owns disjoint slots in fresh buffers.
        common_dtype = torch.promote_types(
            probability_paths.dtype, joint_probabilities.dtype
        )
        probability_paths = probability_paths.to(dtype=common_dtype)
        values = joint_probabilities.to(dtype=common_dtype)
        # Only the functional write runs the native autocast dtype check.
        device = probability_paths.device.type
        if (
            common_dtype in (torch.float16, torch.bfloat16)
            and is_autocast_available(device)
            and torch.is_autocast_enabled(device)
            and torch.get_autocast_dtype(device) != common_dtype
        ):
            return probability_paths.index_copy(0, selected_positions, values)
        return probability_paths.index_copy_(0, selected_positions, values)
