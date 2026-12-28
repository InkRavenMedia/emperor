from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol, cast

import torch
from torch import Tensor, nn

from emperor._validation import (
    AdaptiveGroupingTraversal,
    RecurrentSlotLayout,
)
from emperor.compression._projection_validation import (
    RowProjectionValidator,
    TokenProjectionValidator,
)
from emperor.config import ConfigBase
from emperor.linears import LinearAbstract, LinearLayer, LinearLayerConfig
from emperor.nn import ForwardSchedule, Module, TokenAxisModel

if TYPE_CHECKING:
    from emperor.augmentations.adaptive_parameters import (
        AdaptiveParameterAugmentationConfig,
    )
    from emperor.layers import LayerState

    class _SequenceModel(Protocol):
        def forward_sequence(self, hidden: Tensor) -> LayerState: ...


@dataclass(frozen=True)
class TokenProjection:
    channels: int
    sequence: bool
    shared: bool

    VALIDATOR = TokenProjectionValidator

    @staticmethod
    def block_input(model: nn.Module, slots: Tensor) -> Tensor:
        # A custom stack's final activation can save its output for backward.
        # An enclosed block is free to operate on those slots in-place.
        if slots.requires_grad and type(model) is not LinearLayer:
            return slots.clone()
        return slots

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
        self.VALIDATOR.validate_bound_model(projection)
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
        output, loss = self.run_vectors(
            model, vectors, width, state_type, batch_calls, hidden.size(0)
        )
        restored = (
            output.transpose(1, 2).contiguous()
            if self.sequence
            else output.reshape(*hidden.shape[:-1], width)
        )
        return restored, loss

    def run_vectors(
        self,
        model: nn.Module,
        vectors: Tensor,
        width: int,
        state_type: type[LayerState],
        batch_calls: bool,
        batch_size: int,
    ) -> tuple[Tensor, Tensor | None]:
        with RecurrentSlotLayout.bind(vectors.size(1), batch_first=True):
            if batch_calls:
                rows = vectors.size(1) * (vectors.size(0) // batch_size)
                with ForwardSchedule.batched_calls(
                    batch_size, 1 if self.shared else rows
                ):
                    result = self.__run_model(model, vectors, state_type)
                output, loss = result.hidden, result.loss
            else:
                results: list[LayerState] = []
                for image in vectors.chunk(batch_size):
                    if not self.sequence or image.size(0) == 1:
                        results.append(self.__run_model(model, image, state_type))
                        continue
                    # Several independent feature rows still belong to one image.
                    with ForwardSchedule.once_per_recurrent_run():
                        results.extend(
                            self.__run_model(model, row.unsqueeze(0), state_type)
                            for row in image
                        )
                output = torch.cat([result.hidden for result in results])
                loss = state_type.sum_losses(*(result.loss for result in results))
        self.VALIDATOR.validate_output(output, vectors, width)
        return output.to(vectors.dtype), loss

    @staticmethod
    def __run_model(
        model: nn.Module, vectors: Tensor, state_type: type[LayerState]
    ) -> LayerState:
        if isinstance(model, LinearAbstract):
            return state_type.run_tensor_module(model, vectors)
        return cast("_SequenceModel", model).forward_sequence(vectors)


class RowProjection(Module):
    """Project the last dimension of [batch, rows, features] with row isolation."""

    VALIDATOR = RowProjectionValidator

    def __init__(
        self, config: ConfigBase | None, input_dim: int, output_dim: int
    ) -> None:
        super().__init__()
        template = config if config is not None else LinearLayerConfig(bias_flag=True)
        self.VALIDATOR.validate_projection_template(template)
        self.cfg = TokenAxisModel(input_dim, output_dim).prepare(template)
        self.VALIDATOR.validate_projection(self.cfg, rows=None)
        self.output_dim = output_dim
        self.groupings = tuple(
            child
            for _, child in AdaptiveGroupingTraversal(
                self.cfg, root="compression projection"
            ).configs(direct_only=True)
        )
        for child in self.groupings:
            augmentation = cast("AdaptiveParameterAugmentationConfig", child)
            grouping = augmentation.grouping_config
            assert grouping is not None
            augmentation.grouping_config = grouping.for_recurrent_slots()
        self.model = self.cfg.build()
        self._projection = TokenProjection(channels=1, sequence=True, shared=False)
        self._batch_calls = self._projection.can_batch(self.model)

    def forward(
        self,
        vectors: Tensor,
        state_type: type[LayerState],
        *,
        batch_size: int | None = None,
    ) -> tuple[Tensor, Tensor | None]:
        if self.groupings:
            with RecurrentSlotLayout.bind(vectors.size(1), batch_first=True):
                AdaptiveGroupingTraversal(
                    self.groupings, root="compression projection"
                ).validate_sequence_input(
                    sequence_length=vectors.size(1), input_order="BATCH_FIRST"
                )
        return self._projection.run_vectors(
            self.model,
            vectors,
            self.output_dim,
            state_type,
            self._batch_calls,
            vectors.size(0) if batch_size is None else batch_size,
        )
