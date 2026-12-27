from __future__ import annotations

from copy import deepcopy

from emperor.neuron._config import NeuronClusterConfig
from emperor.neuron._validation.entry import EntrySamplerValidator
from emperor.sampler import (
    BranchRouterConfig,
    RouterConfig,
    SamplerConfig,
)


class EntrySampler:
    VALIDATOR = EntrySamplerValidator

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
            cls.VALIDATOR.validate_explicit_sampler(cfg.entry_sampler_config, count)
            sampler = deepcopy(cfg.entry_sampler_config)

        if sampler.router_config is None:
            sampler.validate_for_router_input_dim()
            cls.VALIDATOR.validate_entry_logit_width(sampler, terminal.input_dim)
        else:
            sampler.validate_for_router_input_dim(terminal.input_dim)
        return sampler

    @classmethod
    def __derive(cls, template: SamplerConfig, count: int) -> SamplerConfig:
        sampler = deepcopy(template)
        sampler.balancing_config = None
        sampler.selection_config = None
        cls.VALIDATOR.validate_terminal_router(sampler)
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
