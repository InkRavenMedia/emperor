from typing import TYPE_CHECKING, cast

from torch import Tensor

from emperor._validation import ValidatorBase
from emperor.neuron._validation.common import NeuronValidationMixin

if TYPE_CHECKING:
    from emperor.neuron._config import TerminalConfig, TerminalRoutingTreeConfig
    from emperor.neuron._terminal.core import Terminal
    from emperor.neuron._terminal.routing import RoutingTreeDelegate
    from emperor.neuron._terminal.routing_tree_topology import (
        RoutingTreeNodePlan,
        RoutingTreePlan,
    )
    from emperor.sampler import SamplerConfig


class RoutingTreeDelegateValidator(ValidatorBase):
    @staticmethod
    def validate_routing_tree_config(
        routing_tree_config: "TerminalRoutingTreeConfig | None",
    ) -> None:
        if routing_tree_config is None:
            raise ValueError("RoutingTreeDelegate requires routing_tree_config.")

    @classmethod
    def validate_routing_tree_plan(
        cls,
        model: "RoutingTreeDelegate",
        routing_tree_plan: "RoutingTreePlan",
    ) -> None:
        cls.validate_plan_sampler_configs(
            input_dim=model.input_dim,
            leaf_sampler_config=model.leaf_sampler_config,
            direction_sampler_config=model.direction_sampler_config,
            routing_tree_plan=routing_tree_plan,
        )

    @classmethod
    def validate_plan_sampler_configs(
        cls,
        *,
        input_dim: int,
        leaf_sampler_config: "SamplerConfig",
        direction_sampler_config: "SamplerConfig",
        routing_tree_plan: "RoutingTreePlan",
    ) -> None:
        cls.__validate_sampler_templates(leaf_sampler_config, direction_sampler_config)
        for node in routing_tree_plan.walk():
            cls.__validate_node_sampler_config(
                node,
                routing_tree_plan,
                input_dim,
                leaf_sampler_config,
                direction_sampler_config,
            )

    @staticmethod
    def __validate_sampler_templates(
        leaf_sampler_config: "SamplerConfig",
        direction_sampler_config: "SamplerConfig",
    ) -> None:
        from emperor.sampler import RouterConfig

        for template_name, sampler_template in (
            ("sampler_config", leaf_sampler_config),
            (
                "routing_tree_config.direction_sampler_config",
                direction_sampler_config,
            ),
        ):
            if sampler_template.has_routing_policy:
                raise ValueError("Routing variants require a flat Terminal.")
            if not isinstance(sampler_template.router_config, RouterConfig):
                raise ValueError(
                    f"{template_name}.router_config must be a RouterConfig for "
                    "Terminal routing trees; routerless direct-logit sampling is "
                    "available only in flat mode."
                )

    @classmethod
    def __validate_node_sampler_config(
        cls,
        node: "RoutingTreeNodePlan",
        routing_tree_plan: "RoutingTreePlan",
        input_dim: int,
        leaf_sampler_config: "SamplerConfig",
        direction_sampler_config: "SamplerConfig",
    ) -> None:
        from emperor.neuron._terminal.routing.node import RoutingTreeNode

        if node.is_leaf:
            cls.__validate_leaf_node(node, routing_tree_plan)
        else:
            cls.__validate_direction_node(
                node, len(node.children), routing_tree_plan.direction_top_k[node.level]
            )
        derived_config = RoutingTreeNode.sampler_config_for_node(
            node,
            routing_tree_plan,
            input_dim,
            leaf_sampler_config,
            direction_sampler_config,
        )
        derived_config.validate_for_router_input_dim(input_dim)

    @classmethod
    def __validate_leaf_node(
        cls,
        node: "RoutingTreeNodePlan",
        routing_tree_plan: "RoutingTreePlan",
    ) -> None:
        if len(node.connection_indices) < routing_tree_plan.leaf_top_k:
            raise ValueError(
                "Terminal routing tree leaf "
                f"{cls._format_tree_path(node.path)} contains "
                f"{len(node.connection_indices)} connections, fewer than "
                "sampler_config.top_k="
                f"{routing_tree_plan.leaf_top_k}."
            )

    @staticmethod
    def _format_tree_path(path: tuple[int, ...]) -> str:
        if not path:
            return "<root>"
        return ".".join(str(branch) for branch in path)

    @classmethod
    def __validate_direction_node(
        cls,
        node: "RoutingTreeNodePlan",
        num_children: int,
        level_top_k: int,
    ) -> None:
        if num_children < 2:
            raise ValueError(
                "Terminal routing tree internal node "
                f"{cls._format_tree_path(node.path)} must contain at least "
                f"two nonempty spatial regions, received {num_children}."
            )
        if num_children < level_top_k:
            raise ValueError(
                "Terminal routing tree internal node "
                f"{cls._format_tree_path(node.path)} contains "
                f"{num_children} nonempty regions, fewer than "
                f"direction_top_k[{node.level}]={level_top_k}."
            )

    @staticmethod
    def validate_forward_inputs(
        model: "RoutingTreeDelegate",
        input_matrix: object,
        skip_mask: Tensor | None,
    ) -> None:
        if not isinstance(input_matrix, Tensor):
            raise TypeError(
                "input_matrix must be a Tensor, "
                f"received {type(input_matrix).__name__}."
            )

        if input_matrix.dim() != 2 or input_matrix.shape[-1] != model.input_dim:
            raise ValueError(
                "Terminal routing tree input must have shape "
                f"(batch_size, {model.input_dim}), received "
                f"{tuple(input_matrix.shape)}."
            )

        if skip_mask is not None:
            raise ValueError(
                "Terminal routing trees do not accept a shared skip_mask; each "
                "conditionally executed node manages its own sampler state."
            )

    @staticmethod
    def validate_derived_router(derived_config: "SamplerConfig") -> None:
        if derived_config.router_config is None:
            raise ValueError(
                "Terminal routing trees require learned router_config values for "
                "both direction and connection sampler templates."
            )

    @staticmethod
    def validate_connection_rows(
        coordinate_rows: tuple[tuple[int, int, int], ...],
    ) -> None:
        if not coordinate_rows:
            raise ValueError("Terminal routing tree requires at least one connection.")

    @classmethod
    def validate_composition(
        cls,
        delegate: "type[RoutingTreeDelegate]",
        cfg: "TerminalConfig",
        coordinates: Tensor,
    ) -> None:
        tree = cfg.routing_tree_config
        leaf = cfg.sampler_config
        cls.validate_routing_tree_config(tree)
        assert tree is not None and leaf is not None and cfg.input_dim is not None
        plan = delegate.compile_plan_for_tree(coordinates, tree, leaf)
        cls.validate_plan_sampler_configs(
            input_dim=cfg.input_dim,
            leaf_sampler_config=leaf,
            direction_sampler_config=delegate.direction_sampler_for_tree(tree, leaf),
            routing_tree_plan=plan,
        )


class Validator(ValidatorBase, NeuronValidationMixin):
    OPTIONAL_FIELDS = {"routing_tree_config"}

    @classmethod
    def validate_config_fields(cls, cfg: "TerminalConfig") -> None:
        cls.validate_required_fields(cfg)
        cls.validate_field_types(cfg)
        cls.validate_connection_shape(cfg)
        cls.validate_routing_tree_config_fields(cfg)
        cls.validate_positive_integer("input_dim", cfg.input_dim)
        cls.validate_integer("x_axis_position", cfg.x_axis_position)
        cls.validate_integer("y_axis_position", cfg.y_axis_position)
        cls.validate_integer("z_axis_position", cfg.z_axis_position)

    @staticmethod
    def validate_connection_shape(cfg: "TerminalConfig") -> None:
        from emperor.neuron._options import TerminalConnectionShapeOptions

        if not isinstance(cfg.connection_shape, TerminalConnectionShapeOptions):
            raise TypeError(
                "connection_shape must be a TerminalConnectionShapeOptions "
                f"for TerminalConfig, got {type(cfg.connection_shape).__name__}."
            )

    @classmethod
    def validate_routing_tree_config_fields(cls, cfg: "TerminalConfig") -> None:
        routing_tree_config = cfg.routing_tree_config
        if routing_tree_config is None:
            return
        cls.__validate_routing_tree_config_type(routing_tree_config)
        cls.__validate_routing_tree_depth(routing_tree_config)
        cls.__validate_direction_levels(routing_tree_config)
        cls.__validate_direction_sampler_config(
            routing_tree_config.direction_sampler_config
        )
        assert cfg.sampler_config is not None
        cls.__validate_leaf_top_k(cfg.sampler_config.top_k)

    @staticmethod
    def __validate_routing_tree_config_type(routing_tree_config: object) -> None:
        from emperor.neuron._config import TerminalRoutingTreeConfig

        if not isinstance(routing_tree_config, TerminalRoutingTreeConfig):
            raise TypeError(
                "routing_tree_config must be a TerminalRoutingTreeConfig for "
                f"TerminalConfig, got {type(routing_tree_config).__name__}."
            )

    @staticmethod
    def __validate_routing_tree_depth(
        routing_tree_config: "TerminalRoutingTreeConfig",
    ) -> None:
        from emperor.neuron._options import TerminalRoutingTreeDepthOptions

        if not isinstance(
            routing_tree_config.depth,
            TerminalRoutingTreeDepthOptions,
        ):
            raise TypeError(
                "routing_tree_config.depth must be a "
                "TerminalRoutingTreeDepthOptions, got "
                f"{type(routing_tree_config.depth).__name__}."
            )

    @classmethod
    def __validate_direction_levels(
        cls,
        routing_tree_config: "TerminalRoutingTreeConfig",
    ) -> None:
        assert routing_tree_config.depth is not None
        expected_direction_levels = routing_tree_config.depth.value - 1
        cls._validate_direction_tuple(
            "routing_tree_config.direction_branch_counts",
            routing_tree_config.direction_branch_counts,
            expected_direction_levels,
        )
        cls._validate_direction_tuple(
            "routing_tree_config.direction_top_k",
            routing_tree_config.direction_top_k,
            expected_direction_levels,
        )

    @staticmethod
    def _validate_direction_tuple(
        field_name: str,
        value: object,
        expected_length: int,
    ) -> None:
        if not isinstance(value, tuple):
            raise TypeError(
                f"{field_name} must be a tuple, got {type(value).__name__}."
            )
        values = cast(tuple[object, ...], value)
        if len(values) != expected_length:
            raise ValueError(
                f"{field_name} must contain depth - 1 ({expected_length}) entries, "
                f"received {len(values)}."
            )
        for level, item in enumerate(values):
            if not isinstance(item, int) or isinstance(item, bool) or item <= 0:
                raise ValueError(
                    f"{field_name}[{level}] must be a positive integer, "
                    f"received {item!r}."
                )

    @staticmethod
    def __validate_direction_sampler_config(direction_sampler_config: object) -> None:
        from emperor.sampler import SamplerConfig

        if direction_sampler_config is not None and not isinstance(
            direction_sampler_config,
            SamplerConfig,
        ):
            raise TypeError(
                "routing_tree_config.direction_sampler_config must be a "
                f"SamplerConfig or None, got {type(direction_sampler_config).__name__}."
            )

    @staticmethod
    def __validate_leaf_top_k(leaf_top_k: object) -> None:
        if (
            not isinstance(leaf_top_k, int)
            or isinstance(leaf_top_k, bool)
            or leaf_top_k <= 0
        ):
            raise ValueError(
                "sampler_config.top_k must be a positive integer for a Terminal "
                f"routing tree, received {leaf_top_k!r}."
            )

    @classmethod
    def validate(cls, model: "Terminal") -> None:
        if model.routing_tree_config is None:
            cls.validate_flat_sampler(
                model.sampler_config, model.input_dim, model.total_neuron_connections
            )

    @classmethod
    def validate_flat_sampler(
        cls, sampler_config: "SamplerConfig", input_dim: int, total_connections: int
    ) -> None:
        cls.__validate_connection_count(
            "sampler_config.num_experts", sampler_config.num_experts, total_connections
        )
        router_config = sampler_config.router_config
        if router_config is None:
            cls.validate_logits_only_input_dim(sampler_config, input_dim)
            return
        cls.__validate_router_connection_count(router_config, total_connections)

    @classmethod
    def __validate_connection_count(
        cls, field: str, num_experts: int | None, total_connections: int
    ) -> None:
        cls.validate_positive_integer(field, num_experts)
        if num_experts != total_connections:
            raise ValueError(
                f"{field} must equal Terminal total_neuron_connections, received "
                f"num_experts={num_experts} and "
                f"total_neuron_connections={total_connections}."
            )

    @staticmethod
    def validate_logits_only_input_dim(
        sampler_config: "SamplerConfig", input_dim: int
    ) -> None:
        required_width = sampler_config.required_logit_width()
        if input_dim != required_width:
            raise ValueError(
                "sampler_config.router_config is required when Terminal input_dim "
                "does not equal the required logit width, received "
                f"input_dim={input_dim} and required_logit_width={required_width}."
            )

    @classmethod
    def __validate_router_connection_count(
        cls, router_config: object, total_connections: int
    ) -> None:
        from emperor.sampler import RouterConfig

        if not isinstance(router_config, RouterConfig):
            raise TypeError(
                "sampler_config.router_config must be a RouterConfig for Terminal, "
                f"got {type(router_config).__name__}."
            )
        cls.__validate_connection_count(
            "sampler_config.router_config.num_experts",
            router_config.num_experts,
            total_connections,
        )

    @classmethod
    def validate_config_composition(cls, cfg: "TerminalConfig") -> None:
        from emperor.neuron._terminal.connection_topology import TargetCoordinateBuilder
        from emperor.neuron._terminal.routing import RoutingTreeDelegate

        cls.validate_config_fields(cfg)
        builder = TargetCoordinateBuilder(cfg)
        if cfg.routing_tree_config is not None:
            RoutingTreeDelegate.validate_composition(cfg, builder.build())
            return
        assert cfg.input_dim is not None and cfg.sampler_config is not None
        cls.validate_flat_sampler(
            cfg.sampler_config, cfg.input_dim, builder.get_total_neuron_connections()
        )
        cfg.sampler_config.validate_for_router_input_dim(cfg.input_dim)

    @classmethod
    def validate_forward_input(cls, model: "Terminal", input: Tensor) -> None:
        cls.validate_tensor_rank("Terminal input", input, 2)
        if input.shape[-1] != model.input_dim:
            raise ValueError(
                "Terminal input feature dimension must match input_dim, "
                f"received input_dim={model.input_dim} and input shape "
                f"{tuple(input.shape)}."
            )

    @staticmethod
    def validate_offset_shape(shape: object) -> None:
        from emperor.neuron._options import TerminalConnectionShapeOptions

        if (
            type(shape) is not TerminalConnectionShapeOptions
            or shape is TerminalConnectionShapeOptions.BOX
        ):
            raise ValueError(f"Unsupported terminal connection shape: {shape!r}")

    @staticmethod
    def validate_routing_logits_support(sample_with_logits: object) -> None:
        if sample_with_logits is None:
            raise ValueError(
                "Physical routing observations require a sampler with dense routing logits."
            )
