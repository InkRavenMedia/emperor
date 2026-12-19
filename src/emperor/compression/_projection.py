"""Bind and run rectangular projections for compression and restoration."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol, cast

import torch
from torch import Tensor, nn

from emperor._validation import (
    AdaptiveGroupingTraversal,
    ConfigurationVisit,
    RecurrentSlotLayout,
)
from emperor.config import ConfigBase
from emperor.linears import LinearAbstract, LinearLayer, LinearLayerConfig
from emperor.nn import ForwardSchedule, TokenAxisModel

if TYPE_CHECKING:
    from emperor.layers import LayerStackConfig, LayerState

    class _SequenceModel(Protocol):
        def forward_sequence(self, hidden: Tensor) -> LayerState: ...


class TokenProjectionValidator:
    @classmethod
    def validate_projection(cls, config: ConfigBase, *, rows: int) -> None:
        # A directional model receives a fresh state with no caller routing.
        for visit in ConfigurationVisit.walk(config, "TOKEN_MIXER or suffix generator"):
            child = visit.config
            if getattr(child, "compression_config", None) is not None:
                raise ValueError(
                    f"{visit.path} cannot recursively compress a projection."
                )
            mode = getattr(child, "routing_initialization_mode", None)
            if getattr(mode, "name", None) == "DISABLED":
                raise ValueError(f"{visit.path} cannot use external expert routing.")
            if (
                getattr(child, "compute_expert_mixture_flag", None) is False
                and getattr(child, "routing_width", None) != 1
            ):
                raise ValueError(f"{visit.path} must return one row per input.")
        stack = cast("LayerStackConfig", getattr(config, "stack_config", config))
        layer = getattr(stack, "layer_config", None)
        if stack is config:
            model = getattr(
                layer if layer is not None else config, "layer_model_config", None
            )
            if hasattr(model, "expert_model_config"):
                raise ValueError(
                    "TOKEN_MIXER and suffix generator experts require a MixtureOfExpertsModelConfig."
                )
            if model is not None and not isinstance(model, LinearLayerConfig):
                raise TypeError(
                    "TOKEN_MIXER and suffix generator layer templates require a linear projection."
                )
        if layer is not None:
            has_rectangular_layer = stack.input_dim != stack.output_dim or (
                stack.num_layers != 1 and stack.input_dim != stack.hidden_dim
            )
            if has_rectangular_layer and (layer.residual_config or layer.gate_config):
                raise ValueError(
                    "TOKEN_MIXER and suffix generation need stable dimensions for residuals and gates."
                )
        AdaptiveGroupingTraversal(
            config, root="TOKEN_MIXER or suffix generator"
        ).validate_sequence_input(sequence_length=rows, input_order="BATCH_FIRST")

    @staticmethod
    def validate_output(output: object, vectors: Tensor, width: int) -> None:
        if (
            not isinstance(output, Tensor)
            or output.shape != (*vectors.shape[:2], width)
            or output.device != vectors.device
            or (
                output.dtype != vectors.dtype
                and not (
                    vectors.dtype == torch.float32
                    and torch.is_autocast_enabled(vectors.device.type)
                    and output.dtype == torch.get_autocast_dtype(vectors.device.type)
                )
            )
        ):
            raise ValueError(
                "Token-axis projections must preserve row layout, dtype and device "
                f"and produce width {width}."
            )


@dataclass(frozen=True)
class TokenProjection:
    """Prepare a fresh model and preserve example boundaries during execution.

    The compressor registers the resulting module directly so checkpoint keys
    stay independent of this shared execution policy.
    """

    channels: int
    sequence: bool
    shared: bool

    VALIDATOR = TokenProjectionValidator

    def prepare(self, config: object, input_dim: int, output_dim: int) -> ConfigBase:
        if config is None:
            config = LinearLayerConfig(bias_flag=True)
        if (
            not isinstance(config, ConfigBase)
            or not {"input_dim", "output_dim"}.issubset(config.__dataclass_fields__)
            or not (
                isinstance(config, LinearLayerConfig)
                or callable(getattr(config.registry_owner(), "forward_sequence", None))
            )
        ):
            raise TypeError(
                "TOKEN_MIXER and suffix generation require a linear, layer stack, "
                "expert model or recurrent composition."
            )
        projection = TokenAxisModel(input_dim, output_dim).prepare(config)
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
        if shared and not any(shared):
            raise ValueError(
                "share_parameters_flag needs at least one adaptive linear projection."
            )

    def __bind_channel_sharing(self, config: ConfigBase) -> bool:
        layer = getattr(config, "layer_config", None)
        projection = config if layer is None else layer.layer_model_config
        if not isinstance(projection, LinearLayerConfig):
            raise ValueError(
                "Channel sharing requires linear projections or linear stacks."
            )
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
        # A feature-only input has one position per row. It never uses the
        # batch as a sequence, even for sequence-aware models such as Soft MoE.
        vectors = (
            hidden.transpose(1, 2)
            if self.sequence
            else hidden.reshape(-1, 1, hidden.size(-1))
        )
        with RecurrentSlotLayout.bind(vectors.size(1), batch_first=True):
            if batch_calls:
                # The schedule advances once per image, regardless of how
                # many channel rows each projection sees.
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
                # A router's capacity and auxiliary losses belong to one
                # example. Grouping and arbitrary generators can also change
                # the number of rows covered by a single adaptive update.
                results = [
                    self.__run_model(model, image, state_type)
                    for image in vectors.chunk(hidden.size(0))
                ]
                output = torch.cat([result.hidden for result in results])
                loss = state_type.sum_losses(*(result.loss for result in results))
        self.VALIDATOR.validate_output(output, vectors, width)
        # Autocast can lower a projection's precision. Restore the caller's
        # storage dtype before combining the output with other positions.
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
