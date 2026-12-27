from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol, cast

import torch
from torch import Tensor, nn

from emperor._validation import (
    RecurrentSlotLayout,
)
from emperor.compression._validation import TokenProjectionValidator
from emperor.config import ConfigBase
from emperor.linears import LinearAbstract, LinearLayer, LinearLayerConfig
from emperor.nn import ForwardSchedule, TokenAxisModel

if TYPE_CHECKING:
    from emperor.layers import LayerState

    class _SequenceModel(Protocol):
        def forward_sequence(self, hidden: Tensor) -> LayerState: ...


@dataclass(frozen=True)
class TokenProjection:
    channels: int
    sequence: bool
    shared: bool

    VALIDATOR = TokenProjectionValidator

    def prepare(self, config: object, input_dim: int, output_dim: int) -> ConfigBase:
        if config is None:
            config = LinearLayerConfig(bias_flag=True)
        self.VALIDATOR.validate_projection_template(config)
        projection = TokenAxisModel(input_dim, output_dim).prepare(
            cast(ConfigBase, config)
        )
        self.VALIDATOR.validate_projection(
            projection, rows=self.channels if self.sequence else 1
        )
        return projection

    def bind_channel_sharing(self, *models: ConfigBase | None) -> None:
        if not self.shared:
            return
        shared = [
            self.__bind_channel_sharing(model) for model in models if model is not None
        ]
        self.VALIDATOR.validate_channel_sharing(shared)

    def __bind_channel_sharing(self, config: ConfigBase) -> bool:
        layer = getattr(config, "layer_config", None)
        projection = config if layer is None else layer.layer_model_config
        self.VALIDATOR.validate_shared_projection(projection)
        share = getattr(projection, "share_across_channels", None)
        if share is None:
            return False
        share(self.channels)
        return True

    def can_batch(self, model: nn.Module) -> bool:
        if isinstance(model, LinearAbstract):
            if type(model) is LinearLayer:
                return True
            generation = getattr(model, "supports_batched_generation", None)
            return generation is not None and generation(shared=self.shared)
        layers = getattr(model, "layers", None)
        cfg = getattr(model, "cfg", None)
        if not isinstance(layers, nn.Sequential) or any(
            getattr(cfg, name, None)
            for name in (
                "shared_gate_config",
                "shared_halting_config",
                "shared_memory_config",
            )
        ):
            return False
        for layer in layers:
            if not isinstance(layer.model, LinearAbstract) or not self.can_batch(
                layer.model
            ):
                return False
            if any(
                getattr(layer.cfg, name, None)
                for name in (
                    "dropout_probability",
                    "gate_config",
                    "halting_config",
                    "memory_config",
                    "residual_config",
                    "compression_config",
                )
            ):
                return False
        return True

    def project(
        self,
        model: nn.Module,
        hidden: Tensor,
        width: int,
        state_type: type[LayerState],
        batch_calls: bool,
    ) -> tuple[Tensor, Tensor | None]:
        vectors = (
            hidden.transpose(1, 2)
            if self.sequence
            else hidden.reshape(-1, 1, hidden.size(-1))
        )
        with RecurrentSlotLayout.bind(vectors.size(1), batch_first=True):
            if batch_calls:
                rows = (
                    vectors.size(1)
                    if self.sequence
                    else vectors.size(0) // hidden.size(0)
                )
                with ForwardSchedule.batched_calls(
                    hidden.size(0), 1 if self.shared else rows
                ):
                    result = self.__run_model(model, vectors, state_type)
                output, loss = result.hidden, result.loss
            else:
                results = [
                    self.__run_model(model, image, state_type)
                    for image in vectors.chunk(hidden.size(0))
                ]
                output = torch.cat([result.hidden for result in results])
                loss = state_type.sum_losses(*(result.loss for result in results))
        self.VALIDATOR.validate_output(output, vectors, width)
        output = output.to(vectors.dtype)
        restored = (
            output.transpose(1, 2).contiguous()
            if self.sequence
            else output.reshape(*hidden.shape[:-1], width)
        )
        return restored, loss

    @staticmethod
    def __run_model(
        model: nn.Module, vectors: Tensor, state_type: type[LayerState]
    ) -> LayerState:
        if isinstance(model, LinearAbstract):
            return state_type.run_tensor_module(model, vectors)
        return cast("_SequenceModel", model).forward_sequence(vectors)
