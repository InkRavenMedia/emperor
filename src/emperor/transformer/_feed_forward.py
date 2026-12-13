from copy import deepcopy
from dataclasses import dataclass, fields
from types import EllipsisType
from typing import TYPE_CHECKING, cast

import torch.nn.functional as F
from torch import Tensor

from emperor.config import ConfigBase, optional_field
from emperor.layers import (
    Layer,
    LayerStackConfig,
    MirroredLayerStackConfig,
    RecurrentCompositionConfig,
)
from emperor.nn import Module
from emperor.transformer._feed_forward_validation import (
    FeedForwardValidator,
    SwiGLUFeedForwardValidator,
)
from emperor.transformer._grouping import GroupedConsumers, excluded_tokens
from emperor.transformer._validation import validate_config_family

if TYPE_CHECKING:
    from emperor.experts import MixtureOfExpertsModelConfig


@dataclass
class SwiGLUFeedForwardConfig(ConfigBase):
    input_dim: int | None = optional_field("Input feature width.")
    output_dim: int | None = optional_field("Output feature width.")
    hidden_dim: int | None = optional_field(
        "Width of the two gated intermediate branches."
    )

    def _registry_owner(self) -> type:
        return SwiGLUFeedForward


class SwiGLUFeedForward(Module):
    """Three native dense, bias-free projections implementing SwiGLU."""

    VALIDATOR = SwiGLUFeedForwardValidator

    def __init__(
        self,
        cfg: SwiGLUFeedForwardConfig,
        overrides: SwiGLUFeedForwardConfig | None = None,
    ) -> None:
        from emperor.linears import LinearLayerConfig

        super().__init__()
        validate_config_family(cfg, overrides, SwiGLUFeedForwardConfig)
        self.cfg = self._override_config(cfg, overrides)
        self.VALIDATOR.validate_config(self.cfg)
        self.input_dim = cast(int, self.cfg.input_dim)
        self.output_dim = cast(int, self.cfg.output_dim)
        self.gate = LinearLayerConfig(
            input_dim=self.cfg.input_dim,
            output_dim=self.cfg.hidden_dim,
            bias_flag=False,
        ).build()
        self.up = LinearLayerConfig(
            input_dim=self.cfg.input_dim,
            output_dim=self.cfg.hidden_dim,
            bias_flag=False,
        ).build()
        self.down = LinearLayerConfig(
            input_dim=self.cfg.hidden_dim,
            output_dim=self.cfg.output_dim,
            bias_flag=False,
        ).build()

    def forward(self, features: Tensor) -> tuple[Tensor, Tensor]:
        self.VALIDATOR.validate_input(features, self.input_dim)
        leading_shape = features.shape[:-1]
        flat_features = features.reshape(-1, self.input_dim)
        hidden = F.silu(self.gate(flat_features)) * self.up(flat_features)
        output = self.down(hidden).reshape(*leading_shape, self.output_dim)
        return output, output.new_zeros(())


@dataclass
class FeedForwardConfig(ConfigBase):
    input_dim: int | None = optional_field("Feed-forward input feature dimension.")
    output_dim: int | None = optional_field("Feed-forward output feature dimension.")
    stack_config: "LayerStackConfig | MixtureOfExpertsModelConfig | RecurrentCompositionConfig | None" = optional_field(  # noqa: E501
        "Either a LayerStackConfig (plain feed-forward stack), a "
        "MixtureOfExpertsModelConfig (mixture-of-experts model that manages its "
        "own routing state), or a concrete recurrent composition wrapping either "
        "form. "
        "Depth lives on the inner config."
    )

    def _registry_owner(self) -> type:
        return FeedForward


class FeedForward(Module):
    VALIDATOR = FeedForwardValidator

    def __init__(
        self,
        cfg: "FeedForwardConfig",
        overrides: "FeedForwardConfig | None" = None,
    ) -> None:
        super().__init__()
        validate_config_family(cfg, overrides, FeedForwardConfig)
        self.cfg = self._override_config(cfg, overrides)
        self.uses_soft_moe = self.VALIDATOR.uses_soft_moe(self.cfg.stack_config)
        self.VALIDATOR.validate(self)
        self.input_dim = cast(int, self.cfg.input_dim)
        self.output_dim = cast(int, self.cfg.output_dim)
        self.stack_config = cast(ConfigBase, self.cfg.stack_config)
        self.grouping = GroupedConsumers.resolve(
            self.stack_config, root="FeedForward.stack_config"
        )
        self.model = self.__build_stack_model()

    def __build_stack_model(self) -> Module:
        mirrored_config = self.__mirror_stack_config(
            self.stack_config,
            input_dim=self.input_dim,
            output_dim=self.output_dim,
        )
        return mirrored_config.build()

    def __mirror_stack_config(
        self,
        stack_config: ConfigBase,
        *,
        input_dim: int,
        output_dim: int,
    ) -> ConfigBase:
        from emperor.experts import MixtureOfExpertsModelConfig

        if isinstance(stack_config, LayerStackConfig):
            return self.__mirror_layers(stack_config, input_dim, output_dim)
        if isinstance(stack_config, MixtureOfExpertsModelConfig):
            mirrored = deepcopy(stack_config)
            mirrored.input_dim = input_dim
            mirrored.output_dim = output_dim
            mirrored.stack_config = self.__mirror_layers(
                cast(LayerStackConfig, mirrored.stack_config), input_dim, output_dim
            )
            return mirrored
        recurrent_config = cast(RecurrentCompositionConfig, stack_config)
        mirrored = deepcopy(recurrent_config)
        mirrored.input_dim = input_dim
        mirrored.output_dim = output_dim
        mirrored.map_transition_configs(
            lambda transition_config: self.__mirror_stack_config(
                transition_config,
                input_dim=output_dim,
                output_dim=output_dim,
            )
        )
        return mirrored

    @staticmethod
    def __mirror_layers(
        stack: LayerStackConfig, input_dim: int, output_dim: int
    ) -> MirroredLayerStackConfig:
        if isinstance(stack, MirroredLayerStackConfig):
            mirrored = deepcopy(stack)
            mirrored.input_dim = input_dim
            mirrored.output_dim = output_dim
            return mirrored
        values = {
            field.name: deepcopy(getattr(stack, field.name))
            for field in fields(LayerStackConfig)
        }
        values.update(input_dim=input_dim, output_dim=output_dim)
        return MirroredLayerStackConfig(**values)

    def forward(
        self,
        input_batch: Tensor,
        *,
        padding_mask: Tensor | None = None,
        batch_first: bool | EllipsisType = ...,
        causal_prefix_flag: bool = False,
    ) -> tuple[Tensor, Tensor]:
        """Omitted layout follows direct sequence grouping, otherwise batch-first."""
        self.VALIDATOR.validate_forward_inputs(self, input_batch)
        if batch_first is ...:
            batch_first = self.grouping.default_batch_first
        self.VALIDATOR.validate_padding_layout(input_batch, padding_mask, batch_first)
        if self.uses_soft_moe:
            return self.__forward_soft_moe(
                input_batch, padding_mask, batch_first, causal_prefix_flag
            )
        self.grouping.validate_padding(padding_mask)
        if self.grouping.enabled and input_batch.ndim == 3:
            self.grouping.validate_sequence(input_batch, batch_first=batch_first)
        return self.__forward_rows(input_batch, padding_mask, batch_first)

    def __forward_rows(
        self, inputs: Tensor, padding_mask: Tensor | None, batch_first: bool
    ) -> tuple[Tensor, Tensor]:
        rows = inputs.reshape(-1, self.input_dim)
        valid_rows = None
        if padding_mask is not None:
            excluded = excluded_tokens(padding_mask)
            if not batch_first:
                excluded = excluded.transpose(0, 1)
            valid_rows = ~excluded.reshape(-1)
            rows = rows[valid_rows]

        state = Layer.run_model_from_hidden(self.model, rows)
        output = state.hidden
        if valid_rows is not None:
            restored = output.new_zeros(valid_rows.numel(), self.output_dim)
            output = restored.index_copy(0, valid_rows.nonzero().squeeze(1), output)
        output = output.view(*inputs.shape[:-1], self.output_dim)
        loss = state.loss if state.loss is not None else inputs.new_zeros(())
        return output, loss

    def __forward_soft_moe(
        self,
        inputs: Tensor,
        padding_mask: Tensor | None,
        batch_first: bool,
        causal_prefix_flag: bool,
    ) -> tuple[Tensor, Tensor]:
        from emperor.experts import MixtureOfExpertsLayerState

        tokens = inputs if batch_first else inputs.transpose(0, 1)
        active = None
        if padding_mask is not None:
            active = ~excluded_tokens(padding_mask).unsqueeze(-1)
            tokens = tokens.masked_fill(~active, 0)
        state = self.model(
            MixtureOfExpertsLayerState(
                hidden=tokens, skip_mask=active, causal_prefix_flag=causal_prefix_flag
            )
        )
        output = (
            state.hidden if active is None else state.hidden.masked_fill(~active, 0)
        )
        if not batch_first:
            output = output.transpose(0, 1)
        loss = state.loss if state.loss is not None else inputs.new_zeros(())
        return output, loss
