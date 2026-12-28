from copy import deepcopy
from dataclasses import fields
from functools import partial
from types import EllipsisType
from typing import cast

from torch import Tensor

from emperor.config import ConfigBase
from emperor.layers import (
    Layer,
    LayerStackConfig,
    MirroredLayerStackConfig,
    RecurrentCompositionConfig,
)
from emperor.nn import Module
from emperor.supervision import SupervisionContext
from emperor.transformer._feed_forward.config import FeedForwardConfig
from emperor.transformer._feed_forward.validation import FeedForwardValidator
from emperor.transformer._grouping import GroupedConsumers
from emperor.transformer._validation import TransformerValidator


class FeedForward(Module):
    VALIDATOR = FeedForwardValidator
    CONFIG_VALIDATOR = TransformerValidator

    def __init__(
        self,
        cfg: "FeedForwardConfig",
        overrides: "FeedForwardConfig | None" = None,
    ) -> None:
        super().__init__()
        self.CONFIG_VALIDATOR.validate_config_family(cfg, overrides, FeedForwardConfig)
        self.cfg = self._override_config(cfg, overrides)
        self.uses_soft_moe = self.VALIDATOR.uses_soft_moe(self.cfg.stack_config)
        self.VALIDATOR.validate(self)
        self.input_dim = cast(int, self.cfg.input_dim)
        self.output_dim = cast(int, self.cfg.output_dim)
        self.stack_config = cast(ConfigBase, self.cfg.stack_config)
        self.grouping = GroupedConsumers.resolve(
            self.stack_config, root="FeedForward.stack_config"
        )

        mirrored_config = self.__mirror_stack(
            self.stack_config, input_dim=self.input_dim
        )
        self.model = mirrored_config.build()

    def __mirror_stack(self, stack: ConfigBase, *, input_dim: int) -> ConfigBase:
        from emperor.experts import MixtureOfExpertsModelConfig

        if isinstance(stack, LayerStackConfig):
            return self.__mirror_layers(stack, input_dim)
        if isinstance(stack, MixtureOfExpertsModelConfig):
            mirrored = deepcopy(stack)
            mirrored.input_dim = input_dim
            mirrored.output_dim = self.output_dim
            mirrored.stack_config = self.__mirror_layers(
                cast(LayerStackConfig, mirrored.stack_config), input_dim
            )
            return mirrored

        recurrent = deepcopy(cast(RecurrentCompositionConfig, stack))
        recurrent.input_dim = input_dim
        recurrent.output_dim = self.output_dim
        recurrent.map_transition_configs(
            partial(self.__mirror_stack, input_dim=self.output_dim)
        )
        return recurrent

    def __mirror_layers(
        self, stack: LayerStackConfig, input_dim: int
    ) -> MirroredLayerStackConfig:
        if isinstance(stack, MirroredLayerStackConfig):
            mirrored = deepcopy(stack)
            mirrored.input_dim = input_dim
            mirrored.output_dim = self.output_dim
            return mirrored
        values = {
            field.name: deepcopy(getattr(stack, field.name))
            for field in fields(LayerStackConfig)
        }
        values.update(input_dim=input_dim, output_dim=self.output_dim)
        return MirroredLayerStackConfig(**values)

    def forward(
        self,
        input_batch: Tensor,
        *,
        padding_mask: Tensor | None = None,
        batch_first: bool | EllipsisType = ...,
        causal_prefix_flag: bool = False,
    ) -> tuple[Tensor, Tensor]:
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
            excluded = self.grouping.excluded_tokens(padding_mask)
            if not batch_first:
                excluded = excluded.transpose(0, 1)
            valid_rows = ~excluded.reshape(-1)
            rows = rows[valid_rows]

        scope = SupervisionContext.current()
        if scope is None or inputs.ndim != 3:
            state = Layer.run_model_from_hidden(self.model, rows)
        else:
            selected = (
                valid_rows.nonzero().flatten() if valid_rows is not None else None
            )
            with scope.projection(
                inputs.size(1 if batch_first else 0),
                batch_first=batch_first,
                selected=selected,
            ):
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
            active = ~self.grouping.excluded_tokens(padding_mask).unsqueeze(-1)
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
