from __future__ import annotations

from typing import TYPE_CHECKING

from torch import Tensor

from emperor._validation import DistributedForward
from emperor.neuron._terminal.routing.node import RoutingTreeNode
from emperor.neuron._terminal.routing_tree_topology import RoutingTreeCompiler
from emperor.neuron._terminal.validation import RoutingTreeDelegateValidator
from emperor.nn import Module
from emperor.sampler import SamplerConfig, SamplerModel

if TYPE_CHECKING:
    from emperor.neuron._config import TerminalConfig, TerminalRoutingTreeConfig
    from emperor.neuron._terminal.routing_tree_topology import RoutingTreePlan


class RoutingTreeDelegate(Module):
    VALIDATOR = RoutingTreeDelegateValidator

    def __init__(
        self,
        cfg: TerminalConfig,
        neuron_connections: Tensor,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.VALIDATOR.validate_routing_tree_config(cfg.routing_tree_config)
        assert cfg.routing_tree_config is not None
        assert cfg.sampler_config is not None and cfg.input_dim is not None
        self.input_dim = cfg.input_dim
        self.leaf_sampler_config = cfg.sampler_config
        self.routing_tree_config = cfg.routing_tree_config
        self.direction_sampler_config = self.__direction_sampler(
            self.routing_tree_config, self.leaf_sampler_config
        )
        self.neuron_connections = neuron_connections
        self.plan = self.compile_routing_tree_plan()
        self.output_width = self.plan.output_width
        self.root = self.__build_routing_tree_root_node()

    @staticmethod
    def __direction_sampler(
        tree: TerminalRoutingTreeConfig, leaf_sampler: SamplerConfig
    ) -> SamplerConfig:
        return tree.direction_sampler_config or leaf_sampler

    @staticmethod
    def __compile_plan(
        coordinates: Tensor,
        tree: TerminalRoutingTreeConfig,
        leaf_sampler: SamplerConfig,
    ) -> RoutingTreePlan:
        assert leaf_sampler.top_k is not None
        return RoutingTreeCompiler(coordinates, tree, leaf_sampler.top_k).compile()

    @classmethod
    def validate_composition(cls, cfg: TerminalConfig, coordinates: Tensor) -> None:
        tree = cfg.routing_tree_config
        leaf = cfg.sampler_config
        cls.VALIDATOR.validate_routing_tree_config(tree)
        assert tree is not None and leaf is not None and cfg.input_dim is not None
        plan = cls.__compile_plan(coordinates, tree, leaf)
        cls.VALIDATOR.validate_plan_sampler_configs(
            input_dim=cfg.input_dim,
            leaf_sampler_config=leaf,
            direction_sampler_config=cls.__direction_sampler(tree, leaf),
            routing_tree_plan=plan,
        )

    def compile_routing_tree_plan(self) -> RoutingTreePlan:
        plan = self.__compile_plan(
            self.neuron_connections, self.routing_tree_config, self.leaf_sampler_config
        )
        self.VALIDATOR.validate_routing_tree_plan(self, plan)
        return plan

    def __build_routing_tree_root_node(self) -> RoutingTreeNode:
        return RoutingTreeNode(
            input_dim=self.input_dim,
            plan=self.plan,
            node_plan=self.plan.root,
            leaf_sampler_config=self.leaf_sampler_config,
            direction_sampler_config=self.direction_sampler_config,
        )

    def sample_probabilities_and_indices(
        self,
        input_matrix: Tensor,
        skip_mask: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, None, Tensor]:
        self.VALIDATOR.validate_forward_inputs(self, input_matrix, skip_mask)

        # The root sampler is unconditional. A rank can skip any subtree.
        DistributedForward.check_conditional(self.root.branches)
        self.__reset_runtime_observations()
        probabilities, connection_indices, auxiliary_loss = self.root.route(
            input_matrix
        )
        sorted_probabilities, sorted_path_indices = probabilities.sort(
            dim=1,
            descending=True,
            stable=True,
        )
        sorted_connection_indices = connection_indices.gather(
            1,
            sorted_path_indices,
        )
        return sorted_probabilities, sorted_connection_indices, None, auxiliary_loss

    def __reset_runtime_observations(self) -> None:
        for module in self.modules():
            if isinstance(module, SamplerModel):
                module.reset_runtime_observation()
