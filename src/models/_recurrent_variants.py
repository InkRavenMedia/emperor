from dataclasses import dataclass, fields, replace
from types import ModuleType
from typing import Any, TypeVar, cast, get_type_hints

from emperor.config import ConfigBase
from emperor.halting import (
    AdaptiveComputationTimeConfig,
    HaltingConfig,
    HaltingHiddenStateModeOptions,
    StickBreakingConfig,
)
from emperor.layers import (
    HierarchicalReasoningModelRecurrentConfig,
    LastLayerBiasOptions,
    LayerNormPositionOptions,
    LayerStackConfig,
    NormalizationOptions,
    RecurrentCompositionConfig,
    RecurrentLayerConfig,
    ResidualConfig,
    TinyRecursiveModelRecurrentConfig,
)
from emperor.linears import LinearLayerConfig
from model_runtime.packages.runtime_values import validate_runtime_default_value_types
from models._adaptive_config_types import adaptive_config_types
from models._attention_settings import strict_float_validation
from models._compression import StackCompressionOptions, stack_compression_updates
from models._halting import build_weighted_halting
from models._projection_model import projection_stack_config
from models._recurrent_roles import (
    REASONING_OPTIONS,
    RecurrentRoleOptions,
    bind_variant,
    declare_role_options,
    scoped_roles,
    validate_package_option,
)
from models._residual_stack import build_residual_config

_Block = TypeVar("_Block", bound=ConfigBase)


@dataclass(frozen=True, kw_only=True)
class RecurrentHaltingModelOptions(StackCompressionOptions):
    recurrent_halting_model_config: LayerStackConfig | None = None

    @staticmethod
    def declare(namespace: dict[str, Any]) -> None:
        key = "RECURRENT_HALTING_MODEL_CONFIG"
        namespace[key] = None
        namespace["__annotations__"][key] = LayerStackConfig | None
        namespace.setdefault("_CONFIG_FIELD_METADATA_ALIASES", {})[key] = (
            "RECURRENT_HALTING_OPTION"
        )
        namespace.setdefault("_CONFIG_OBJECT_TYPES", {})[key] = adaptive_config_types()
        conditions = {
            "RECURRENT_FLAG": (True,),
            "RECURRENT_STACK_HALTING_FLAG": (True,),
            "RECURRENT_HALTING_OPTION": (AdaptiveComputationTimeConfig,),
        }
        skipped = namespace.get("CONFIG_SCHEMA_SKIP_KEYS", set())
        skipped.difference_update(conditions)
        skipped.discard("RECURRENT_HALTING_THRESHOLD")
        namespace.setdefault("CONFIG_FIELD_APPLICABILITY", {})[key] = conditions

    def configure_stack(self, stack: _Block) -> _Block | RecurrentCompositionConfig:
        stack = self.configure_compression(stack)
        model = self.recurrent_halting_model_config
        if model is None:
            return stack
        if not isinstance(stack, RecurrentCompositionConfig) or not isinstance(
            stack.halting_config, AdaptiveComputationTimeConfig
        ):
            raise ValueError("recurrent_halting_model_config requires recurrent ACT.")
        halting = stack.halting_config
        gate = HaltingConfig.scalar_gate_stack(
            model, halting.input_dim or stack.output_dim
        )
        return replace(stack, halting_config=replace(halting, halting_gate_config=gate))


@dataclass(frozen=True, kw_only=True)
class RecurrentVariantOptions(RecurrentHaltingModelOptions, RecurrentRoleOptions):
    recurrent_composition_option: type[RecurrentCompositionConfig] = (
        RecurrentLayerConfig
    )
    recurrent_variant_config: RecurrentLayerConfig | None = None
    recurrent_latent_updates_per_answer_update: int = 2
    recurrent_answer_update_count: int = 2
    recurrent_high_cycles: int = 2
    recurrent_low_cycles: int = 2
    recurrent_initialization_standard_deviation: float = 1.0

    def configure_stack(self, stack: _Block) -> _Block | RecurrentCompositionConfig:
        configured = super().configure_stack(stack)
        if not isinstance(configured, RecurrentLayerConfig):
            self.validate_roles(False, self.recurrent_composition_option)
            if self.recurrent_variant_config is not None:
                raise ValueError(
                    "recurrent_variant_config requires recurrent_flag=True."
                )
            if self.recurrent_composition_option is RecurrentLayerConfig:
                return configured
            raise ValueError(
                "Selecting a recurrent composition requires recurrent_flag=True."
            )
        return self.build_composition(configured)

    def build_composition(
        self, stack: RecurrentLayerConfig
    ) -> RecurrentCompositionConfig:
        option = cast(object, self.recurrent_composition_option)
        self.validate_roles(True, self.recurrent_composition_option)
        if self.recurrent_composition_option in REASONING_OPTIONS:
            return bind_variant(
                cast(type[RecurrentLayerConfig], self.recurrent_composition_option),
                stack,
                self.recurrent_variant_config,
            )
        if self.recurrent_variant_config is not None:
            raise ValueError(
                "recurrent_variant_config requires a compatible reasoning option."
            )
        if option is RecurrentLayerConfig:
            return stack
        if not isinstance(option, type) or not issubclass(
            option, RecurrentCompositionConfig
        ):
            raise TypeError(
                "recurrent_composition_option must be a concrete RecurrentCompositionConfig subclass"
            )
        if stack.block_config is None:
            raise ValueError(
                "A recurrent composition requires the package processing stack."
            )
        values = {
            field.name: getattr(stack, field.name)
            for field in fields(RecurrentLayerConfig)
        }
        values.update(
            **self.role_configs(stack.block_config),
            initialization_standard_deviation=self.recurrent_initialization_standard_deviation,
            latent_updates_per_answer_update=self.recurrent_latent_updates_per_answer_update,
            answer_update_count=self.recurrent_answer_update_count,
            high_cycles=self.recurrent_high_cycles,
            low_cycles=self.recurrent_low_cycles,
        )
        composition = option(
            **{
                field.name: values[field.name]
                for field in fields(option)
                if field.name in values
            }
        )
        composition.registry_owner()
        return composition


@dataclass(frozen=True, kw_only=True)
class TranslationVariantOptions(RecurrentVariantOptions):
    encoder_recurrent_high_block_config: ConfigBase | None = None
    encoder_recurrent_low_block_config: ConfigBase | None = None
    decoder_recurrent_high_block_config: ConfigBase | None = None
    decoder_recurrent_low_block_config: ConfigBase | None = None

    def for_stage(self, stage: str) -> RecurrentVariantOptions:
        overrides = scoped_roles(self, stage)
        return replace(self, **overrides) if overrides else self


@dataclass(frozen=True, kw_only=True)
class RecurrentResidualOptions(RecurrentVariantOptions):
    recurrent_residual_connection_option: type[ResidualConfig] | None = None
    recurrent_residual_block_size: int | None = None
    recurrent_residual_rms_norm_epsilon: float | None = None

    def _build_residual_config(self) -> ResidualConfig | None:
        return build_residual_config(
            self.recurrent_residual_connection_option,
            False,
            residual_block_size=self.recurrent_residual_block_size,
            residual_rms_norm_epsilon=self.recurrent_residual_rms_norm_epsilon,
        )

    def configure_stack(self, stack: _Block) -> _Block | RecurrentCompositionConfig:
        if self.recurrent_residual_connection_option is not None:
            if not isinstance(stack, RecurrentLayerConfig):
                raise ValueError(
                    "Selecting a recurrent residual requires recurrent_flag=True."
                )
            stack = replace(stack, residual_config=self._build_residual_config())
        return super().configure_stack(stack)


@dataclass(frozen=True, kw_only=True)
class ParametricRecurrentOptions(RecurrentResidualOptions):
    recurrent_flag: bool = False
    recurrent_max_steps: int = 2
    recurrent_initial_iterations: int = 2
    recurrent_iteration_increment: int = 1
    recurrent_forward_calls_before_iteration_increment: int = 1
    recurrent_smooth_iteration_growth_flag: bool = False
    recurrent_no_gradient_transition_count: int | None = None
    recurrent_gradient_transition_count: int | None = None
    recurrent_layer_norm_position: LayerNormPositionOptions = (
        LayerNormPositionOptions.BEFORE
    )
    recurrent_normalization: NormalizationOptions = NormalizationOptions.RMS_NORM
    recurrent_stack_halting_flag: bool = False
    recurrent_halting_option: type[HaltingConfig] = StickBreakingConfig
    recurrent_halting_threshold: float = 0.999

    def _halting_config(self, stack: ConfigBase) -> HaltingConfig | None:
        if not self.recurrent_stack_halting_flag:
            if (
                self.recurrent_halting_option is not StickBreakingConfig
                or self.recurrent_halting_threshold != 0.999
            ):
                raise ValueError(
                    "Set recurrent_stack_halting_flag to select a recurrent halting policy."
                )
            return None
        strict_float_validation(__package__).halting_threshold(
            "recurrent_halting_threshold", self.recurrent_halting_threshold
        )
        width = getattr(stack, "output_dim", None)
        if not self.recurrent_flag or type(width) is not int:
            raise ValueError(
                "Recurrent halting requires a recurrent stack with a known output width."
            )
        gate = projection_stack_config(
            LinearLayerConfig(bias_flag=True), hidden_dim=width, num_layers=1
        )
        return build_weighted_halting(
            self.recurrent_halting_option,
            threshold=self.recurrent_halting_threshold,
            min_steps=1,
            ponder_cost_weight=0.0,
            dropout_probability=0.0,
            hidden_state_mode=HaltingHiddenStateModeOptions.RAW,
            halting_gate_config=replace(
                gate,
                input_dim=width,
                output_dim=2,
                last_layer_bias_option=LastLayerBiasOptions.DISABLED,
            ),
        )

    def configure_stack(self, stack: _Block) -> _Block | RecurrentCompositionConfig:
        halting = self._halting_config(stack)
        if self.recurrent_flag:
            configured = RecurrentLayerConfig(
                block_config=stack,
                halting_config=halting,
                max_steps=self.recurrent_max_steps,
                initial_iterations=self.recurrent_initial_iterations,
                iteration_increment=self.recurrent_iteration_increment,
                forward_calls_before_iteration_increment=self.recurrent_forward_calls_before_iteration_increment,
                smooth_iteration_growth_flag=self.recurrent_smooth_iteration_growth_flag,
                gradient_transition_count=self.recurrent_gradient_transition_count,
                no_gradient_transition_count=self.recurrent_no_gradient_transition_count,
                recurrent_layer_norm_position=self.recurrent_layer_norm_position,
                recurrent_normalization=self.recurrent_normalization,
            )
            return super().configure_stack(configured)
        return super().configure_stack(stack)


def declare_variant_options(
    namespace: dict[str, Any],
    options_type: type[RecurrentVariantOptions] = RecurrentVariantOptions,
) -> None:
    namespace["_RECURRENT_VARIANT_OPTIONS_TYPE"] = options_type
    RecurrentHaltingModelOptions.declare(namespace)
    aliases = namespace.setdefault("_CONFIG_FIELD_METADATA_ALIASES", {})
    hints = get_type_hints(options_type)
    for field in fields(options_type):
        key = field.name.upper()
        if (
            key not in namespace
            and field.name not in StackCompressionOptions.__dataclass_fields__
        ):
            namespace[key] = field.default
            namespace["__annotations__"][key] = hints[field.name]
            aliases[key] = "RECURRENT_FLAG"
    for option in (
        RecurrentLayerConfig,
        TinyRecursiveModelRecurrentConfig,
        HierarchicalReasoningModelRecurrentConfig,
    ):
        namespace[option.__name__] = option
    declare_role_options(
        namespace, translation=issubclass(options_type, TranslationVariantOptions)
    )


def variant_updates(
    values: dict[str, Any], source: ModuleType, base: RecurrentVariantOptions | None
) -> dict[str, Any]:
    updates: dict[str, Any] = dict(stack_compression_updates(values, source, base))
    options_type: type[RecurrentVariantOptions] = source._RECURRENT_VARIANT_OPTIONS_TYPE
    for field in fields(options_type):
        key = field.name
        if key in updates:
            continue
        default = getattr(base, key, getattr(source, key.upper()))
        updates[key] = values.pop(key, default)
    validate_package_option(updates["recurrent_composition_option"], source.__name__)
    if updates["recurrent_halting_model_config"] is not None and values.get(
        "recurrent_halting_stack_independent_flag"
    ):
        raise ValueError(
            "Choose either recurrent_halting_model_config or an independent halting stack."
        )
    validate_runtime_default_value_types(
        updates, package=source.__name__, config_module=source
    )
    return updates


DEFAULT_VARIANT_OPTIONS = RecurrentVariantOptions()
