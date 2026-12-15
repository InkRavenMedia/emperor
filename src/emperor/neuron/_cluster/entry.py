"""Prepare the effective sampler for the initial entry plane before allocating neurons."""

from __future__ import annotations

from copy import deepcopy

from emperor.neuron._config import NeuronClusterConfig
from emperor.neuron._validation.common import NeuronValidationMixin
from emperor.sampler import (
    BranchRouterConfig,
    CentroidRouterConfig,
    RouterConfig,
    SamplerConfig,
)


class EntrySampler(NeuronValidationMixin):
    @classmethod
    def resolve(cls, cfg: NeuronClusterConfig) -> SamplerConfig:
        columns = cfg.initial_x_axis_total_neurons or cfg.x_axis_total_neurons
        rows = cfg.initial_y_axis_total_neurons or cfg.y_axis_total_neurons
        assert columns is not None and rows is not None
        count = columns * rows
        assert cfg.neuron_config is not None
        terminal = cfg.neuron_config.terminal_config
        assert terminal is not None and terminal.input_dim is not None
        if cfg.entry_sampler_config is None:
            assert terminal.sampler_config is not None
            sampler = cls.__derive(terminal.sampler_config, count)
        else:
            sampler = cls.__explicit(cfg.entry_sampler_config, count)

        if sampler.router_config is None:
            sampler.validate_for_router_input_dim()
            cls.__validate_entry_logit_width(sampler, terminal.input_dim)
        else:
            sampler.validate_for_router_input_dim(terminal.input_dim)
        return sampler

    @staticmethod
    def __derive(template: SamplerConfig, count: int) -> SamplerConfig:
        sampler = deepcopy(template)
        sampler.balancing_config = None
        sampler.selection_config = None
        if isinstance(sampler.router_config, CentroidRouterConfig):
            raise ValueError(
                "Centroid Terminals require a separate entry_sampler_config."
            )
        if isinstance(sampler.router_config, BranchRouterConfig):
            router = sampler.router_config
            sampler.router_config = RouterConfig(
                input_dim=router.input_dim,
                num_experts=count,
                noisy_topk_flag=False,
                model_config=router.model_config,
            )
        assert sampler.top_k is not None and sampler.num_topk_samples is not None
        sampler.num_experts = count
        sampler.top_k = min(sampler.top_k, count)
        sampler.num_topk_samples = min(sampler.num_topk_samples, sampler.top_k)
        if sampler.top_k == 1:
            sampler.normalize_probabilities_flag = False
        if sampler.router_config is not None:
            sampler.router_config.num_experts = count
        return sampler

    @classmethod
    def __explicit(cls, sampler: object, count: int) -> SamplerConfig:
        if not isinstance(sampler, SamplerConfig):
            raise TypeError(
                "entry_sampler_config must be a SamplerConfig for "
                f"NeuronClusterConfig, got {type(sampler).__name__}."
            )
        cls.__validate_entry_sampler_dimensions(sampler, count)
        if sampler.router_config is not None:
            cls.__validate_entry_router_dimensions(sampler.router_config, count)
        return deepcopy(sampler)

    @classmethod
    def __validate_entry_sampler_dimensions(
        cls,
        sampler_config: SamplerConfig,
        initialized_entry_count: int,
    ) -> None:
        cls.validate_positive_integer(
            "entry_sampler_config.num_experts",
            sampler_config.num_experts,
        )
        if sampler_config.num_experts != initialized_entry_count:
            raise ValueError(
                "entry_sampler_config.num_experts must equal the initialized "
                "entry coordinate count, received "
                f"num_experts={sampler_config.num_experts} and "
                f"entry_coordinate_count={initialized_entry_count}."
            )
        cls.validate_positive_integer(
            "entry_sampler_config.top_k",
            sampler_config.top_k,
        )
        assert sampler_config.top_k is not None
        if sampler_config.top_k > initialized_entry_count:
            raise ValueError(
                "entry_sampler_config.top_k cannot exceed the initialized entry "
                "coordinate count, received "
                f"top_k={sampler_config.top_k} and "
                f"entry_coordinate_count={initialized_entry_count}."
            )

    @classmethod
    def __validate_entry_router_dimensions(
        cls,
        router_config: object,
        initialized_entry_count: int,
    ) -> None:
        if not isinstance(router_config, RouterConfig):
            raise TypeError(
                "entry_sampler_config.router_config must be a RouterConfig for "
                "NeuronClusterConfig, got "
                f"{type(router_config).__name__}."
            )
        cls.validate_positive_integer(
            "entry_sampler_config.router_config.num_experts",
            router_config.num_experts,
        )
        if router_config.num_experts != initialized_entry_count:
            raise ValueError(
                "entry_sampler_config.router_config.num_experts must equal the "
                "initialized entry coordinate count, received "
                f"num_experts={router_config.num_experts} and "
                f"entry_coordinate_count={initialized_entry_count}."
            )

    @staticmethod
    def __validate_entry_logit_width(
        sampler_config: SamplerConfig, input_dim: int
    ) -> None:
        required_width = sampler_config.required_logit_width()
        if input_dim != required_width:
            raise ValueError(
                "Routerless entry sampler requires input_dim to equal its logit width, "
                f"received input_dim={input_dim} and required_logit_width={required_width}."
            )
