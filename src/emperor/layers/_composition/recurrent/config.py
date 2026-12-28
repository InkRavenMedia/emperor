from __future__ import annotations

from dataclasses import dataclass, field, fields, replace
from typing import TYPE_CHECKING, ClassVar, Protocol, Self, TypeVar, runtime_checkable

from emperor.compression import (
    CompressionConfig,
)
from emperor.config import ConfigBase, optional_field
from emperor.layers._options import LayerNormPositionOptions, NormalizationOptions
from emperor.layers._validation.common import LayerCompressionValidator
from emperor.supervision import SupervisionConfig

if TYPE_CHECKING:
    from collections.abc import Callable

    from emperor.halting import (
        AccelerationConfig,
        HaltingConfig,
        TokenConvergenceConfig,
    )
    from emperor.layers._composition.gate.config import GateCompositionConfig
    from emperor.layers._composition.residual.config import ResidualConfig
    from emperor.memory import DynamicMemoryConfig
    from emperor.sampler import TokenSamplerConfig


@dataclass(kw_only=True)
class RecurrentCompressionConfig(CompressionConfig):
    def with_processing_scorer(
        self, model_config: ConfigBase, input_dim: int | None
    ) -> RecurrentCompressionConfig:
        from emperor.layers._config import LayerConfig

        if self.scorer_config is not None or not self.uses_scorer_template:
            return self
        template = LayerConfig.find_processing_linear_template(model_config)
        return self.with_scorer_template(template, input_dim)


@dataclass
class RecurrentCompositionConfig(ConfigBase):
    VALIDATOR = LayerCompressionValidator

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

    _TRANSITION_CONFIG_FIELDS: ClassVar[tuple[str, ...]] = ()

    stopping_config: AccelerationConfig | TokenConvergenceConfig | None = field(
        default=None,
        kw_only=True,
        metadata={
            "help": "Stop on answer acceleration or decoder token convergence during evaluation."
        },
    )
    compression_config: CompressionConfig | None = field(
        default=None,
        kw_only=True,
        metadata={"help": "Optional token compression around the inner block."},
    )
    input_dim: int | None = optional_field("Input feature dimension.")
    output_dim: int | None = optional_field("Output feature dimension.")
    no_gradient_transition_count: int | None = optional_field(
        "Optional number of initial transition invocations executed without "
        "gradient tracking. Every subsequently executed transition uses gradients. "
        "ACT can predict only when its first eligible answer precedes the final one. "
        "The TRM and HRM defaults track only the final answer. "
        "With smooth iteration growth, explicit zero and an omitted gradient suffix "
        "select the single-chain full-gradient adjacent-depth handoff."
    )
    gradient_transition_count: int | None = optional_field(
        "Exact suffix of active transitions reserved for gradient tracking on "
        "valid inputs. Earlier transitions run under torch.no_grad(). "
        "For ACT predictions, omit this suffix and set a no-gradient prefix. "
        "This controls gradient tracking, not loop growth. Set to None to use the "
        "variant default. Mutually exclusive with no_gradient_transition_count."
    )
    initial_iterations: int | None = optional_field(
        "Starting number of complete outer-loop recurrent iterations executed per "
        "forward call. Required. Set it equal to the variant's maximum iteration "
        "count to use a fixed loop length without gradual growth."
    )
    iteration_increment: int | None = optional_field(
        "Number of complete outer-loop recurrent iterations added to the active loop "
        "length whenever the successful-forward threshold is reached. Growth stops "
        "at the variant's maximum iteration count. Required."
    )
    forward_calls_before_iteration_increment: int | None = optional_field(
        "Number of successful recurrent forward calls required before the active loop "
        "length increases by iteration_increment. The counter advances after each "
        "completed call; failed calls do not count. Required."
    )
    smooth_iteration_growth_flag: bool | None = optional_field(
        "Linearly hand off each one-iteration loop-length increase during the "
        "first half of its successful-forward interval. False or None preserves "
        "hard iteration growth. A positive gradient suffix uses the source/target branch "
        "handoff; an explicit zero no-gradient prefix uses the nested all-gradient "
        "handoff."
    )
    recurrent_layer_norm_position: LayerNormPositionOptions | None = optional_field(
        "Normalization position in the outer recurrent pipeline. TRM runs this "
        "pipeline on answer updates and HRM runs it on high-state updates. "
        "Choose a LayerNormPositionOptions value or DISABLED."
    )
    gate_config: GateCompositionConfig | None = optional_field(
        "Optional recurrent gate config. Set to None to disable."
    )
    residual_config: ResidualConfig | None = optional_field(
        "Optional residual connection applied by the outer recurrent pipeline. "
        "Set to None to disable recurrent residuals."
    )
    halting_config: HaltingConfig | None = optional_field(
        "Optional recurrent adaptive computation module. Set to None to disable."
    )
    memory_config: DynamicMemoryConfig | None = optional_field(
        "Optional dynamic memory module applied by the outer recurrent pipeline. "
        "Set to None to disable memory."
    )
    recurrent_normalization: NormalizationOptions | None = optional_field(
        "Required feature normalization used by the outer recurrent pipeline. "
        "Choose a NormalizationOptions value explicitly, including when "
        "recurrent_layer_norm_position is DISABLED."
    )

    def _registry_owner(self) -> type:
        raise ValueError(
            "RecurrentCompositionConfig is abstract and has no registered recurrent "
            "composition; instantiate a concrete recurrent config instead."
        )

    def transition_configs(self) -> tuple[ConfigBase, ...]:
        return tuple(
            transition_config for _, transition_config in self.transition_config_items()
        )

    def resolve_compression_config(self) -> CompressionConfig | None:
        from emperor.layers._config import LayerConfig

        compression = self.compression_config
        if compression is None:
            return None
        self.VALIDATOR.validate_recurrent_compression(compression, self.output_dim)
        if isinstance(compression, RecurrentCompressionConfig):
            return compression.with_processing_scorer(self, self.output_dim)
        template = LayerConfig.find_processing_linear_template(self)
        return compression.with_scorer_template(template, self.output_dim)

    def transition_config_items(self) -> tuple[tuple[str, ConfigBase], ...]:
        return tuple(
            (field_name, transition_config)
            for field_name in self._TRANSITION_CONFIG_FIELDS
            if (transition_config := getattr(self, field_name)) is not None
        )

    def missing_transition_config_fields(self) -> tuple[str, ...]:
        return tuple(
            field_name
            for field_name in self._TRANSITION_CONFIG_FIELDS
            if getattr(self, field_name) is None
        )

    def map_transition_configs(
        self,
        transform: Callable[[ConfigBase], ConfigBase],
    ) -> None:
        for field_name in self._TRANSITION_CONFIG_FIELDS:
            transition_config = getattr(self, field_name)
            if transition_config is not None:
                setattr(self, field_name, transform(transition_config))


@runtime_checkable
class _RecurrentRoleTemplate(Protocol):
    def with_recurrent_defaults(self) -> ConfigBase: ...


_Template = TypeVar("_Template", bound=ConfigBase)


class RecurrentDefaults:
    def __init__(self, **values: float | int | bool) -> None:
        self._values = tuple(values.items())

    def resolve(self, template: _Template) -> _Template:
        if not self._values:
            return template
        changes: dict[str, object] = {
            name: value
            for name, value in self._values
            if getattr(template, name) is None
        }
        for item in fields(template):
            if item.name in RecurrentLayerConfig.__dataclass_fields__:
                continue
            role = getattr(template, item.name)
            if isinstance(role, ConfigBase) and isinstance(
                role, _RecurrentRoleTemplate
            ):
                resolved = role.with_recurrent_defaults()
                if resolved is not role:
                    changes[item.name] = resolved
        return replace(template, **changes) if changes else template


@dataclass
class RecurrentLayerConfig(RecurrentCompositionConfig):
    _TRANSITION_CONFIG_FIELDS: ClassVar[tuple[str, ...]] = ("block_config",)

    max_steps: int | None = optional_field("Maximum recurrent applications.")
    reinject_original_hidden_flag: bool | None = optional_field(
        "Add the original input hidden tensor to the evolving hidden tensor before "
        "every recurrent block invocation."
    )

    block_config: ConfigBase | None = optional_field(
        "ConfigBase block reused at every recurrent step. The built module must "
        "consume and return LayerState-compatible values and declare input_dim and "
        "output_dim fields."
    )

    DEFAULTS = RecurrentDefaults()

    def with_defaults(self) -> Self:
        return self.DEFAULTS.resolve(self)

    def _registry_owner(self) -> type:
        from emperor.layers._composition.recurrent.variants.standard import (
            RecurrentLayer,
        )

        return RecurrentLayer


@dataclass
class InnerThinkingRecurrentConfig(RecurrentLayerConfig):
    sampler_config: TokenSamplerConfig | None = optional_field(
        "Token sampler selecting and weighting positions for each pass after the "
        "first. Each extra step builds an independent sampler from this config. "
        "Inputs use [..., tokens, features]; blocks must accept variable token "
        "counts. max_steps includes the initial all-token pass."
    )
    thinking_step_scale: float | None = optional_field(
        "Non-negative scale of each selected residual update, before learned "
        "router and per-feature thinking-step weights. None uses 1.0."
    )

    def _registry_owner(self) -> type:
        from emperor.layers._composition.recurrent.variants.inner_thinking import (
            InnerThinkingRecurrent,
        )

        return InnerThinkingRecurrent


@dataclass
class TinyRecursiveModelRecurrentConfig(RecurrentCompositionConfig):
    _TRANSITION_CONFIG_FIELDS: ClassVar[tuple[str, ...]] = ("block_config",)

    block_config: ConfigBase | None = optional_field(
        "ConfigBase transition block shared by latent and answer updates."
    )
    latent_updates_per_answer_update: int | None = optional_field(
        "Number of latent-state transition updates performed before each "
        "answer-state update."
    )
    answer_update_count: int | None = optional_field(
        "Number of answer-state updates performed in one recurrent forward."
    )
    initialization_standard_deviation: float | None = optional_field(
        "Standard deviation for persistent answer and latent initialization buffers."
    )

    def _registry_owner(self) -> type:
        from emperor.layers._composition.recurrent.variants.tiny_recursive_model import (
            TinyRecursiveModelRecurrent,
        )

        return TinyRecursiveModelRecurrent


@dataclass
class HierarchicalReasoningModelRecurrentConfig(RecurrentCompositionConfig):
    _TRANSITION_CONFIG_FIELDS: ClassVar[tuple[str, ...]] = (
        "high_block_config",
        "low_block_config",
    )

    high_block_config: ConfigBase | None = optional_field(
        "ConfigBase transition block used for high-level state updates."
    )
    low_block_config: ConfigBase | None = optional_field(
        "ConfigBase transition block used for low-level state updates."
    )
    high_cycles: int | None = optional_field(
        "Number of high-level clock cycles in one recurrent forward."
    )
    low_cycles: int | None = optional_field(
        "Number of low-level updates in each high-level clock cycle."
    )
    initialization_standard_deviation: float | None = optional_field(
        "Standard deviation for persistent high- and low-state initialization buffers."
    )

    def _registry_owner(self) -> type:
        from emperor.layers._composition.recurrent.variants.hierarchical_reasoning_model import (
            HierarchicalReasoningModelRecurrent,
        )

        return HierarchicalReasoningModelRecurrent
