from typing import TYPE_CHECKING, cast

from torch import Tensor, stack

from emperor.experts._config import (
    DenseMixtureOfExpertsConfig,
    MixtureOfExpertsConfig,
    MixtureOfExpertsLayerConfig,
    MixtureOfExpertsModelConfig,
    SoftMixtureOfExpertsConfig,
    TokenMixtureOfExpertsConfig,
)
from emperor.experts._options import RoutingInitializationMode
from emperor.experts._state import MixtureOfExpertsLayerState
from emperor.experts._validation.model import MixtureOfExpertsModelValidator
from emperor.layers import Layer, LayerStackConfig, LayerState
from emperor.nn import ForwardSchedule, Module

if TYPE_CHECKING:
    from emperor.sampler import SamplerModel


class MixtureOfExpertsModel(Module):
    VALIDATOR = MixtureOfExpertsModelValidator

    def __init__(
        self,
        cfg: MixtureOfExpertsModelConfig,
        overrides: MixtureOfExpertsModelConfig | None = None,
    ) -> None:
        self.VALIDATOR.validate_config_type(cfg)
        self.VALIDATOR.validate_overrides_type(overrides)
        super().__init__()
        self.cfg = self._override_config(cfg, overrides)

        self.input_dim = cast(int, self.cfg.input_dim)
        self.output_dim = cast(int, self.cfg.output_dim)
        self.stack_config = cast(LayerStackConfig, self.cfg.stack_config)
        self.VALIDATOR.validate(self)

        layer = cast(MixtureOfExpertsLayerConfig, self.stack_config.layer_config)
        self.expert_config = cast(MixtureOfExpertsConfig, layer.layer_model_config)
        self.uses_soft_moe = isinstance(self.expert_config, SoftMixtureOfExpertsConfig)
        self.shared_sampler = self.__maybe_create_shared_sampler()
        self.expert_stack = self.stack_config.build()

    def __maybe_create_shared_sampler(self) -> "SamplerModel | None":
        leaf = self.expert_config
        if not isinstance(leaf, TokenMixtureOfExpertsConfig):
            return None
        if leaf.routing_initialization_mode != RoutingInitializationMode.SHARED:
            return None
        return leaf.resolve_sampler_config().build_with_router_input_dim(self.input_dim)

    def forward_sequence(self, hidden: Tensor) -> LayerState:
        if self.uses_soft_moe:
            sequence_state = Layer.run_model_from_hidden(self, hidden)
            return LayerState(hidden=sequence_state.hidden, loss=sequence_state.loss)
        if self.expert_stack.requires_sequence_input:
            # Flat experts route rows. Keep capacity and adaptive compression
            # schedules local to the image that owns those rows.
            Layer.VALIDATOR.validate_sequence_input(hidden)
            results: list[LayerState] = []
            for image in hidden:
                with ForwardSchedule.once_per_recurrent_run():
                    results.append(Layer.run_model_from_hidden(self, image))
            return LayerState(
                hidden=stack([result.hidden for result in results]),
                loss=LayerState.sum_losses(*(result.loss for result in results)),
            )
        return Layer.run_model_on_sequence_rows(self, hidden)

    def forward(self, state: LayerState) -> MixtureOfExpertsLayerState:
        skip_mask = getattr(state, "skip_mask", None)
        routed_state = MixtureOfExpertsLayerState(
            hidden=state.hidden,
            probabilities=getattr(state, "probabilities", None),
            indices=getattr(state, "indices", None),
            skip_mask=skip_mask,
            causal_prefix_flag=getattr(state, "causal_prefix_flag", False),
            loss=state.loss,
            halting_state=state.halting_state,
        )
        if self.uses_soft_moe:
            self.VALIDATOR.validate_soft_forward_inputs(self, state)
            if skip_mask is not None:
                routed_state.hidden = state.hidden.masked_fill(~skip_mask, 0)
            output = self.expert_stack(routed_state)
            if skip_mask is not None:
                output.hidden = output.hidden.masked_fill(~skip_mask, 0)
            return output

        self.VALIDATOR.validate_grouping_forward_inputs(self, state.hidden, skip_mask)
        if self.shared_sampler is None:
            return self.expert_stack(routed_state)

        sampler_loss = self.__apply_shared_routing(routed_state, self.shared_sampler)
        output = self.expert_stack(routed_state)
        output.loss = self.__combine_losses(sampler_loss, output.loss)
        return output

    def __apply_shared_routing(
        self, state: MixtureOfExpertsLayerState, sampler: "SamplerModel"
    ) -> Tensor:
        probabilities, indices, skip_mask, loss = (
            sampler.sample_probabilities_and_indices(state.hidden, state.skip_mask)
        )
        self.VALIDATOR.validate_grouping_forward_inputs(self, state.hidden, skip_mask)
        # A singleton sampler emits an ID even though dense layers need only weights.
        if isinstance(self.expert_config, DenseMixtureOfExpertsConfig):
            indices = None
        state.probabilities = probabilities
        state.indices = indices
        state.skip_mask = skip_mask
        return loss

    @staticmethod
    def __combine_losses(
        shared_sampler_loss: Tensor | None,
        expert_stack_loss: Tensor | None,
    ) -> Tensor | None:
        if shared_sampler_loss is None:
            return expert_stack_loss
        if expert_stack_loss is None:
            return shared_sampler_loss
        return shared_sampler_loss + expert_stack_loss
