from collections.abc import Callable, Iterator
from copy import copy
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Self

from emperor.compression import CompressionAxisOptions, CompressionConfig
from emperor.config import ConfigBase, optional_field
from emperor.layers._composition.gate.config import GateCompositionConfig
from emperor.layers._composition.gate.validation import LayerGateValidator
from emperor.layers._options import (
    ActivationOptions,
    LastLayerBiasOptions,
    LayerGateOptions,
    LayerNormPositionOptions,
    NormalizationOptions,
)
from emperor.supervision import SupervisionConfig

if TYPE_CHECKING:
    from emperor.halting import HaltingConfig
    from emperor.layers._composition.gate import LayerGate
    from emperor.layers._composition.residual.config import ResidualConfig
    from emperor.linears import LinearLayerConfig
    from emperor.memory import DynamicMemoryConfig


_TOKEN_PROCESSING_MODEL_FIELDS = (
    "feed_forward_config",
    "layer_config",
    "layer_model_config",
    "stack_config",
    "experts_config",
    "mixture_config",
    "attention_config",
    "self_attention_config",
    "cross_attention_config",
    "projection_model_config",
    "mixing_model_config",
    "model_config",
)


@dataclass
class GateConfig(GateCompositionConfig):
    gate_dim: int | None = optional_field(
        "Gate feature dimension. Gate model input and output dimensions are both "
        "set to this value."
    )
    option: LayerGateOptions | None = optional_field(
        "Gate composition mode. Use MULTIPLIER to scale the current value or "
        "ADDITION to add gate values to the current value."
    )
    activation: ActivationOptions | None = optional_field(
        "Optional activation applied to gate logits before composition. "
        "Set to None for raw gate values."
    )
    model_config: ConfigBase | None = optional_field(
        "Model that maps the current value to a gate of the same shape."
    )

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
        return cls(
            gate_dim=gate_dim,
            model_config=model_config,
            option=option,
            activation=activation,
        )

    def build_for(self, input_dim: int, output_dim: int) -> "LayerGate":
        return self._registry_owner()(self, GateConfig(gate_dim=output_dim))

    def _registry_owner(self) -> type["LayerGate"]:
        from emperor.layers._composition.gate import LayerGate

        return LayerGate


@dataclass(frozen=True)
class _GateActivation:
    ungated_default: ActivationOptions | None


@dataclass
class LayerConfig(ConfigBase):
    supervision_configs: (
        tuple[SupervisionConfig, ...] | list[SupervisionConfig] | None
    ) = field(
        default=None,
        kw_only=True,
        repr=False,
        metadata={
            "help": "Training objectives at this boundary, evaluated by the enclosing supervised task."
        },
    )
    GATE_VALIDATOR = LayerGateValidator

    def __new__(cls, *args: object, **kwargs: object) -> Self:
        instance = super().__new__(cls)
        instance._activation_supplied = "activation" in kwargs or len(args) > 2
        return instance

    def __setattr__(self, name: str, value: object) -> None:
        if name == "activation" and "activation" in vars(self):
            self._activation_supplied = not isinstance(value, _GateActivation)
        super().__setattr__(name, value)

    def __post_init__(self) -> None:
        super().__post_init__()
        if isinstance(vars(self)["activation"], _GateActivation):
            self._activation_supplied = False
        elif not self._activation_supplied:
            self.use_gate_defaults()

    def use_gate_defaults(self, shared: GateCompositionConfig | None = None) -> Self:
        self._activation_supplied = False
        gate = shared or self.gate_config
        if (
            isinstance(gate, GateCompositionConfig)
            and gate.owns_value_activation()
            and not isinstance(vars(self)["activation"], _GateActivation)
        ):
            object.__setattr__(self, "activation", _GateActivation(self.activation))
        return self

    @property
    def activation_supplied(self) -> bool:
        return getattr(self, "_activation_supplied", self.activation is not None)

    def update(self, other: ConfigBase) -> Self:
        if isinstance(other, LayerConfig):
            self.GATE_VALIDATOR.validate_layer_overrides(self, other)
        super().update(other)
        if isinstance(other, LayerConfig):
            if other.activation is not None or other._activation_supplied:
                self._activation_supplied = other._activation_supplied
        return self

    def resolved_for_gate(
        self, gate_config: GateCompositionConfig | None, *, selected: bool = True
    ) -> Self:
        if (
            not isinstance(gate_config, GateCompositionConfig)
            or not gate_config.owns_value_activation()
        ):
            return self
        self.GATE_VALIDATOR.validate_value_activation(gate_config, self)
        bound = copy(self)
        activation = vars(self)["activation"]
        if not selected and isinstance(activation, _GateActivation):
            activation = activation.ungated_default
        bound.activation = (
            ActivationOptions.DISABLED if selected or activation is None else activation
        )
        bound._activation_supplied = False
        return bound

    input_dim: int | None = optional_field("Input feature dimension.")
    output_dim: int | None = optional_field("Output feature dimension.")
    activation: ActivationOptions | None = optional_field(
        "Activation applied to the layer output."
    )
    dropout_probability: float | None = optional_field(
        "Dropout probability. Use 0.0 to disable."
    )
    layer_norm_position: LayerNormPositionOptions | None = optional_field(
        "Where layer normalization is applied."
    )
    residual_config: "ResidualConfig | None" = optional_field(
        "Optional concrete residual connection config. Set to None to disable. "
        "Residual connections require input_dim == output_dim."
    )
    gate_config: "GateCompositionConfig | None" = optional_field(
        "Optional layer gate config. Set to None to disable."
    )
    halting_config: "HaltingConfig | None" = optional_field(
        "Optional adaptive computation module. Set to None to disable halting."
    )
    memory_config: "DynamicMemoryConfig | None" = optional_field(
        "Optional dynamic memory module. Set to None to disable memory."
    )
    layer_model_config: ConfigBase | None = optional_field(
        "Config for the wrapped module, such as LinearLayerConfig."
    )
    normalization: NormalizationOptions | None = optional_field(
        "Normalization or learned replacement applied at layer_norm_position, "
        "over the last feature dimension. Choose RMS_NORM, LAYER_NORM, "
        "DYNAMIC_TANH, DERF, or experimental DYISRU. Defaults to RMS_NORM when "
        "unspecified. RMS_NORM and LAYER_NORM use epsilon 1e-5. DYNAMIC_TANH "
        "and DERF start with scalar alpha=0.5; DERF shift starts at zero. "
        "DYISRU starts with beta=4, learned through softplus with a 1e-5 floor. "
        "Disable with layer_norm_position=DISABLED."
    )
    compression_config: CompressionConfig | None = field(
        default=None,
        repr=False,
        kw_only=True,
        metadata={
            "help": "Compress around this layer's model. Its pipeline sees the "
            "restored dimensions. Each repeated layer owns a separate compressor."
        },
    )

    @classmethod
    def find_processing_linear_template(
        cls, config: ConfigBase
    ) -> "LinearLayerConfig | None":
        fallback_template = None
        for template, inside_expert in cls.__processing_templates(config):
            if inside_expert:
                return template
            if fallback_template is None:
                fallback_template = template
        return fallback_template

    @classmethod
    def __processing_templates(
        cls, config: ConfigBase, *, inside_expert: bool = False
    ) -> Iterator[tuple["LinearLayerConfig", bool]]:
        from emperor.layers._composition.recurrent.config import (
            RecurrentCompositionConfig,
        )
        from emperor.linears import LinearLayerConfig

        if isinstance(config, LinearLayerConfig):
            yield config, inside_expert
            return
        projection_roots: Callable[[], dict[str, object]] | None = getattr(
            config, "projection_roots", None
        )
        if isinstance(config, RecurrentCompositionConfig):
            children = config.transition_configs()
        elif callable(projection_roots):
            children = (
                getattr(config, "experts_config", None),
                *projection_roots().values(),
            )
        else:
            expert = getattr(config, "expert_model_config", None)
            if isinstance(expert, ConfigBase):
                yield from cls.__processing_templates(expert, inside_expert=True)
                return
            children = (
                getattr(config, name, None) for name in _TOKEN_PROCESSING_MODEL_FIELDS
            )
        for child in children:
            if isinstance(child, ConfigBase):
                yield from cls.__processing_templates(
                    child, inside_expert=inside_expert
                )

    def _registry_owner(self) -> type:
        from emperor.layers._layer import Layer

        return Layer


@dataclass
class LayerStackConfig(ConfigBase):
    supervision_configs: (
        tuple[SupervisionConfig, ...] | list[SupervisionConfig] | None
    ) = field(
        default=None,
        kw_only=True,
        repr=False,
        metadata={
            "help": "Training objectives at this boundary, evaluated by the enclosing supervised task."
        },
    )

    def __post_init__(self) -> None:
        super().__post_init__()
        if (
            isinstance(self.shared_gate_config, GateCompositionConfig)
            and self.shared_gate_config.owns_value_activation()
            and isinstance(self.layer_config, LayerConfig)
            and not self.layer_config.activation_supplied
        ):
            self.layer_config = copy(self.layer_config).use_gate_defaults(
                self.shared_gate_config
            )

    input_dim: int | None = optional_field("Input feature dimension.")
    hidden_dim: int | None = optional_field("Hidden feature dimension.")
    output_dim: int | None = optional_field("Output feature dimension.")
    num_layers: int | None = optional_field("Total number of layers in the stack.")
    apply_output_postprocessing_flag: bool | None = optional_field(
        "Apply activation, dropout, layer normalization, and residual processing "
        "to the final layer."
    )
    last_layer_bias_option: "LastLayerBiasOptions | None" = optional_field(
        "Bias behavior for the final layer."
    )
    shared_gate_config: "GateCompositionConfig | None" = optional_field(
        "Optional shared gate config used by all stack layers."
    )
    shared_halting_config: "HaltingConfig | None" = optional_field(
        "Optional halting config used to build one shared halting module for all "
        "stack layers."
    )
    shared_memory_config: "DynamicMemoryConfig | None" = optional_field(
        "Optional memory config used to build one shared dynamic memory module for "
        "all stack layers."
    )
    layer_config: LayerConfig | None = optional_field(
        "Base layer config used to build each stack layer."
    )
    compression_config: CompressionConfig | None = field(
        default=None,
        repr=False,
        kw_only=True,
        metadata={
            "help": "Compress once around the entire stack. FEATURE changes the "
            "processing width. A matching hidden_dim follows the compressed width."
        },
    )

    def processing_config(self) -> Self:
        compression = self.compression_config
        if compression is None:
            return self
        if compression.axis is not CompressionAxisOptions.FEATURE:
            return replace(self, compression_config=None)
        width = compression.max_slots
        return replace(
            self,
            input_dim=width,
            output_dim=width,
            hidden_dim=width if self.hidden_dim == self.input_dim else self.hidden_dim,
            compression_config=None,
        )

    def _registry_owner(self) -> type:
        from emperor.layers._stack import LayerStack

        return LayerStack


@dataclass
class MirroredLayerStackConfig(LayerStackConfig):
    def _registry_owner(self) -> type:
        from emperor.layers._stack import MirroredLayerStack

        return MirroredLayerStack
