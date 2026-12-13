"""Token routing and combination for independent dense and sparse expert banks."""

from abc import ABC, abstractmethod
from typing import cast

from torch import Tensor

from emperor.experts._base import MixtureOfExperts
from emperor.experts._config import TokenMixtureOfExpertsConfig
from emperor.experts._layers.experts import Experts
from emperor.experts._options import RoutingInitializationMode
from emperor.experts._routing.weighting import ExpertWeightingHandler
from emperor.experts._validation.token import TokenMixtureOfExpertsValidator


class TokenExperts(Experts, ABC):
    """Return one sample-major row per assignment and the summed expert loss."""

    def __init__(self, cfg: TokenMixtureOfExpertsConfig) -> None:
        super().__init__(cfg)
        self.top_k = cast(int, cfg.routing_width)
        self.weighting = ExpertWeightingHandler(cfg)

    @abstractmethod
    def forward(
        self,
        input_batch: Tensor,
        probabilities: Tensor,
        indices: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Route one input row per token to its experts."""

    @abstractmethod
    def forward_assignments(
        self,
        input_batch: Tensor,
        probabilities: Tensor,
        indices: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Execute one input row per assignment without selecting routes again."""


class TokenMixtureOfExperts(MixtureOfExperts):
    VALIDATOR = TokenMixtureOfExpertsValidator
    EXPERTS: type[TokenExperts]

    def __init__(
        self,
        cfg: TokenMixtureOfExpertsConfig,
        overrides: TokenMixtureOfExpertsConfig | None = None,
    ) -> None:
        super().__init__(cfg, overrides)
        token_config = cast(TokenMixtureOfExpertsConfig, self.cfg)
        self.top_k = cast(int, token_config.routing_width)
        self.routing_initialization_mode = token_config.routing_initialization_mode
        self.compute_expert_mixture_flag = token_config.compute_expert_mixture_flag

        self.sampler = None
        if self.routing_initialization_mode == RoutingInitializationMode.LAYER:
            sampler_config = token_config.resolve_sampler_config()
            self.sampler = sampler_config.build_with_router_input_dim(self.input_dim)
        self.expert_modules = self.EXPERTS(token_config)

    def forward(
        self,
        input_batch: Tensor,
        probabilities: Tensor | None = None,
        indices: Tensor | None = None,
        skip_mask: Tensor | None = None,
        *,
        causal_prefix_flag: bool = False,
        preassigned: bool = False,
    ) -> tuple[Tensor, Tensor | None, Tensor]:
        if causal_prefix_flag:
            raise ValueError("Causal prefix routing requires Soft MoE.")
        if preassigned:
            return self.forward_assignments(
                input_batch, probabilities, indices, skip_mask
            )
        self.VALIDATOR.validate_forward_inputs(
            self, input_batch, probabilities, indices, skip_mask
        )

        sampler_loss = input_batch.new_zeros(())
        if self.sampler is not None:
            probabilities, indices, skip_mask, sampler_loss = (
                self.sampler.sample_probabilities_and_indices(input_batch, skip_mask)
            )
            self.VALIDATOR.validate_grouping_skip_mask(self, skip_mask)

        routing_probabilities = cast(Tensor, probabilities)
        expert_outputs, expert_loss = self.expert_modules(
            input_batch, routing_probabilities, indices
        )
        output = self.__combine_expert_rows(expert_outputs, routing_probabilities)
        return output, skip_mask, sampler_loss + expert_loss

    def forward_assignments(
        self,
        input_batch: Tensor,
        probabilities: Tensor | None = None,
        indices: Tensor | None = None,
        skip_mask: Tensor | None = None,
    ) -> tuple[Tensor, Tensor | None, Tensor]:
        """Process expanded token rows, e.g. after attention over individual routes."""
        self.VALIDATOR.validate_reduce_forward_inputs(
            self, input_batch, probabilities, indices, skip_mask
        )
        routing_probabilities = cast(Tensor, probabilities)
        expert_outputs, expert_loss = self.expert_modules.forward_assignments(
            input_batch, routing_probabilities, indices
        )
        output = self.__combine_expert_rows(expert_outputs, routing_probabilities)
        return output, skip_mask, expert_loss

    def __combine_expert_rows(
        self, expert_outputs: Tensor, probabilities: Tensor
    ) -> Tensor:
        weighted_outputs = self.expert_modules.weighting.apply_after(
            expert_outputs, probabilities
        )
        if not self.compute_expert_mixture_flag or self.top_k == 1:
            return weighted_outputs
        output_width = weighted_outputs.size(-1)
        outputs_by_token = weighted_outputs.view(-1, self.top_k, output_width)
        return outputs_by_token.sum(dim=1)
