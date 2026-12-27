from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, Self, cast

from emperor.config import BaseOptions, ConfigBase, optional_field
from emperor.layers._composition.gate.validation import LayerGateValidator
from emperor.layers._options import ActivationOptions, LayerGateOptions

if TYPE_CHECKING:
    from emperor.layers._composition.gate.base import GateCompositionAbstract


class GatePlacementOptions(BaseOptions):
    ALL = 1
    EXPANSION = 2


@dataclass
class GateCompositionConfig(ConfigBase, ABC):
    VALIDATOR = LayerGateValidator
    _FIXED_ACTIVATION = None

    @abstractmethod
    def _registry_owner(self) -> type[GateCompositionAbstract]: ...

    @classmethod
    def parallel(cls) -> bool:
        return False

    @classmethod
    def fixed_activation(cls) -> ActivationOptions | None:
        return cls._FIXED_ACTIVATION

    @classmethod
    def owns_value_activation(cls) -> bool:
        return cls.fixed_activation() is not None

    @classmethod
    def owns_gate_activation(cls) -> bool:
        return cls.fixed_activation() is not None

    @classmethod
    def owns_operation(cls) -> bool:
        return cls.owns_gate_activation()

    @classmethod
    @abstractmethod
    def from_defaults(
        cls,
        *,
        model_config: ConfigBase,
        option: LayerGateOptions | None,
        activation: ActivationOptions | None,
        gate_dim: int | None = None,
        apply_output_postprocessing_flag: bool | None = None,
    ) -> Self: ...

    def validate_binding(self, input_dim: int, output_dim: int) -> None:
        self.VALIDATOR.validate_layer_gate_config(self)

    def update(self, other: ConfigBase) -> Self:
        self.VALIDATOR.validate_runtime_config(self, other, type(self))
        super().update(other)
        return self

    @abstractmethod
    def build_for(self, input_dim: int, output_dim: int) -> GateCompositionAbstract: ...


@dataclass(kw_only=True)
class ParallelGateCompositionConfig(GateCompositionConfig, ABC):
    def __new__(cls, **kwargs: object) -> Self:
        for key in ("activation", "option"):
            if key in kwargs:
                cls.VALIDATOR.validate_assignment(cls, key, kwargs[key])
        return super().__new__(cls)

    input_dim: int | None = optional_field("Input features of the parallel projection.")
    output_dim: int | None = optional_field("Features of the value branch.")
    model_config: ConfigBase | None = optional_field(
        "Model applied to the prepared input before the gate's activation. "
        "The model retains its own activations."
    )
    placement: GatePlacementOptions | None = optional_field(
        "Default to the expansion boundary in a mirrored stack and all sites otherwise."
    )
    activation: ActivationOptions | None = optional_field(
        "Gate activation. None leaves logits unchanged."
    )
    option: LayerGateOptions | None = optional_field(
        "Multiply (default) or add the activated projection."
    )

    @classmethod
    def parallel(cls) -> bool:
        return True

    @classmethod
    def from_defaults(
        cls,
        *,
        model_config: ConfigBase,
        option: LayerGateOptions | None,
        activation: ActivationOptions | None,
        gate_dim: int | None = None,
        apply_output_postprocessing_flag: bool | None = None,
    ) -> Self:
        from emperor.layers._config import LayerStackConfig

        if isinstance(model_config, LayerStackConfig):
            model_config = replace(
                model_config,
                apply_output_postprocessing_flag=(
                    False
                    if apply_output_postprocessing_flag is None
                    else apply_output_postprocessing_flag
                ),
            )
        settings: dict[str, Any] = {}
        if not cls.owns_operation():
            settings["option"] = option
        if not cls.owns_gate_activation():
            settings["activation"] = activation
        return cls(model_config=model_config, **settings)

    def __setattr__(self, name: str, value: object) -> None:
        if name in ("activation", "option"):
            self.VALIDATOR.validate_assignment(type(self), name, value)
        super().__setattr__(name, value)

    def projection_width(self, output_dim: int) -> int:
        return output_dim

    def validate_binding(self, input_dim: int, output_dim: int) -> None:
        self.VALIDATOR.validate_projection(self, input_dim, output_dim)

    def build_for(self, input_dim: int, output_dim: int) -> GateCompositionAbstract:
        self.validate_binding(input_dim, output_dim)
        bound = replace(self, input_dim=input_dim, output_dim=output_dim)
        return cast("GateCompositionAbstract", bound.build())


@dataclass(kw_only=True)
class ParallelGateConfig(ParallelGateCompositionConfig):
    def _registry_owner(self) -> type[GateCompositionAbstract]:
        from .variants.parallel import ParallelGate

        return ParallelGate


@dataclass(kw_only=True)
class GLUGateConfig(ParallelGateCompositionConfig):
    activation: ActivationOptions | None = field(default=None, init=False)
    option: LayerGateOptions | None = field(default=None, init=False)
    _FIXED_ACTIVATION = ActivationOptions.SIGMOID

    def _registry_owner(self) -> type[GateCompositionAbstract]:
        from .variants.glu import GLUGate

        return GLUGate


@dataclass(kw_only=True)
class SwiGLUGateConfig(ParallelGateCompositionConfig):
    activation: ActivationOptions | None = field(default=None, init=False)
    option: LayerGateOptions | None = field(default=None, init=False)
    _FIXED_ACTIVATION = ActivationOptions.SILU

    def _registry_owner(self) -> type[GateCompositionAbstract]:
        from .variants.swiglu import SwiGLUGate

        return SwiGLUGate


@dataclass(kw_only=True)
class GEGLUGateConfig(ParallelGateCompositionConfig):
    activation: ActivationOptions | None = field(default=None, init=False)
    option: LayerGateOptions | None = field(default=None, init=False)
    _FIXED_ACTIVATION = ActivationOptions.GELU

    def _registry_owner(self) -> type[GateCompositionAbstract]:
        from .variants.geglu import GEGLUGate

        return GEGLUGate


@dataclass(kw_only=True)
class ReGLUGateConfig(ParallelGateCompositionConfig):
    activation: ActivationOptions | None = field(default=None, init=False)
    option: LayerGateOptions | None = field(default=None, init=False)
    _FIXED_ACTIVATION = ActivationOptions.RELU

    def _registry_owner(self) -> type[GateCompositionAbstract]:
        from .variants.reglu import ReGLUGate

        return ReGLUGate


@dataclass(kw_only=True)
class BilinearGateConfig(ParallelGateCompositionConfig):
    activation: ActivationOptions | None = field(default=None, init=False)
    option: LayerGateOptions | None = field(default=None, init=False)
    _FIXED_ACTIVATION = ActivationOptions.DISABLED

    def _registry_owner(self) -> type[GateCompositionAbstract]:
        from .variants.bilinear import BilinearGate

        return BilinearGate


@dataclass(kw_only=True)
class SinGLUGateConfig(ParallelGateCompositionConfig):
    activation: ActivationOptions | None = field(default=None, init=False)
    option: LayerGateOptions | None = field(default=None, init=False)
    _FIXED_ACTIVATION = ActivationOptions.SIN

    def _registry_owner(self) -> type[GateCompositionAbstract]:
        from .variants.singlu import SinGLUGate

        return SinGLUGate


@dataclass(kw_only=True)
class TanhGLUGateConfig(ParallelGateCompositionConfig):
    activation: ActivationOptions | None = field(default=None, init=False)
    option: LayerGateOptions | None = field(default=None, init=False)
    _FIXED_ACTIVATION = ActivationOptions.TANH

    def _registry_owner(self) -> type[GateCompositionAbstract]:
        from .variants.tanh_glu import TanhGLUGate

        return TanhGLUGate


@dataclass(kw_only=True)
class MishGLUGateConfig(ParallelGateCompositionConfig):
    activation: ActivationOptions | None = field(default=None, init=False)
    option: LayerGateOptions | None = field(default=None, init=False)
    _FIXED_ACTIVATION = ActivationOptions.MISH

    def _registry_owner(self) -> type[GateCompositionAbstract]:
        from .variants.mish_glu import MishGLUGate

        return MishGLUGate


@dataclass(kw_only=True)
class ResidualMultiplicativeGateConfig(ParallelGateCompositionConfig):
    option: LayerGateOptions | None = field(default=None, init=False)
    zero_init_flag: bool | None = optional_field(
        "Zero the final ordinary linear projection for identity modulation. Requires raw logits."
    )

    @classmethod
    def owns_operation(cls) -> bool:
        return True

    def _registry_owner(self) -> type[GateCompositionAbstract]:
        from .variants.residual_multiplicative import ResidualMultiplicativeGate

        return ResidualMultiplicativeGate


@dataclass(kw_only=True)
class PartialGateConfig(ParallelGateCompositionConfig):
    option: LayerGateOptions | None = field(default=None, init=False)
    zero_init_flag: bool | None = optional_field(
        "Zero the final ordinary linear projection for identity modulation. Requires raw logits."
    )
    channels: int | None = optional_field(
        "Width of the modulated leading channels, from 1 through output_dim."
    )
    fraction: float | None = optional_field(
        "Fraction in (0, 1], default 0.5. Round down with at least one channel."
    )

    @classmethod
    def owns_operation(cls) -> bool:
        return True

    def projection_width(self, output_dim: int) -> int:
        if self.channels is not None:
            return self.channels
        fraction = self.fraction if self.fraction is not None else 0.5
        return max(1, int(fraction * output_dim))

    def _registry_owner(self) -> type[GateCompositionAbstract]:
        from .variants.partial import PartialGate

        return PartialGate


@dataclass(kw_only=True)
class AdaptiveActivationGateConfig(ParallelGateCompositionConfig):
    activation: ActivationOptions | None = field(default=None, init=False)
    option: LayerGateOptions | None = field(default=None, init=False)
    _FIXED_ACTIVATION = ActivationOptions.SIGMOID
    first_activation: ActivationOptions | None = optional_field(
        "First activation candidate, default GELU."
    )
    second_activation: ActivationOptions | None = optional_field(
        "Second activation candidate, default squared ReLU."
    )
    per_feature_flag: bool | None = optional_field(
        "Generate one coefficient per feature instead of one per row."
    )

    def projection_width(self, output_dim: int) -> int:
        return output_dim if self.per_feature_flag else 1

    def _registry_owner(self) -> type[GateCompositionAbstract]:
        from .variants.adaptive_activation import AdaptiveActivationGate

        return AdaptiveActivationGate
