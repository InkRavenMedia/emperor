from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import replace
from types import EllipsisType, ModuleType
from typing import Final, Protocol, TypedDict, TypeVar

from emperor.attention import SoftMixtureAttentionConfig, SparseTopKAttentionConfig
from emperor.config import ConfigBase
from emperor.experts import (
    DenseMixtureOfExpertsConfig,
    DroppedTokenOptions,
    ExpertWeightingPositionOptions,
    MixtureOfExpertsConfig,
    MixtureOfExpertsLayerConfig,
    MixtureOfExpertsModelConfig,
    RoutingInitializationMode,
    SoftMixtureOfExpertsConfig,
    SparseTopKMixtureOfExpertsConfig,
)
from emperor.halting import HaltingConfig
from emperor.layers import (
    ActivationOptions,
    GateCompositionConfig,
    LastLayerBiasOptions,
    LayerConfig,
    LayerNormPositionOptions,
    LayerStackConfig,
    RecurrentCompositionConfig,
    RecurrentLayerConfig,
)
from emperor.linears import LinearLayerConfig
from emperor.memory import DynamicMemoryConfig
from emperor.sampler import RouterConfig, SamplerConfig
from models._controller_stack import build_controller_layer, build_controller_residual
from models._expert_flat_options import OptionRecord
from models._linear_stack import LayerStackSettings
from models._stack_controllers import (
    ExpertMemoryConstructor,
    GateConstructor,
    HaltingConstructor,
    RecurrentConstructor,
)


def validate_expert_gate_targets(
    values: Mapping[str, object] | None, config: ModuleType
) -> None:
    if not values:
        return

    def setting(key: str) -> object:
        return values.get(key, getattr(config, key.upper(), None))

    for prefix in ("", "recurrent_"):
        projection = f"attn_{prefix}gate_composition_option"
        if values.get(projection) is not None and setting(
            "expert_attention_use_kv_expert_models_flag"
        ):
            raise ValueError(
                f"{projection} requires expert_attention_use_kv_expert_models_flag=False."
            )
        router = f"router_{prefix}gate_composition_option"
        if (
            values.get(router) is not None
            and (
                setting("attn_enabled_flag") is False
                or setting("attention_option") is not SparseTopKAttentionConfig
            )
            and (
                setting("expert_option") is SoftMixtureOfExpertsConfig
                or setting("soft_moe_config") is not None
            )
        ):
            raise ValueError(
                f"{router} requires a sampler. Soft MoE uses its own router."
            )


class _ExpertCounts(Protocol):
    @property
    def top_k(self) -> int: ...

    @property
    def num_experts(self) -> int: ...


class _ExpertMixtureOptions(_ExpertCounts, Protocol):
    @property
    def expert_option(self) -> type[MixtureOfExpertsConfig]: ...

    @property
    def routing_initialization_mode(self) -> RoutingInitializationMode: ...

    @property
    def capacity_factor(self) -> float: ...

    @property
    def dropped_token_behavior(self) -> DroppedTokenOptions: ...

    @property
    def compute_expert_mixture_flag(self) -> bool: ...

    @property
    def weighted_parameters_flag(self) -> bool: ...

    @property
    def weighting_position_option(self) -> ExpertWeightingPositionOptions: ...


class _StackMixtureOptions(_ExpertMixtureOptions, OptionRecord, Protocol):
    @property
    def slots_per_expert(self) -> int: ...


class TokenConfigArguments(TypedDict):
    input_dim: int | None
    output_dim: int | None
    num_experts: int
    compute_expert_mixture_flag: bool
    weighted_parameters_flag: bool
    weighting_position_option: ExpertWeightingPositionOptions
    routing_initialization_mode: RoutingInitializationMode
    sampler_config: SamplerConfig | None
    expert_model_config: LayerStackConfig | RecurrentCompositionConfig


class SamplerSettings(Protocol):
    @property
    def threshold(self) -> float: ...

    @property
    def filter_above_threshold(self) -> bool: ...

    @property
    def num_topk_samples(self) -> int: ...

    @property
    def normalize_probabilities_flag(self) -> bool: ...

    @property
    def noisy_topk_flag(self) -> bool: ...

    @property
    def coefficient_of_variation_loss_weight(self) -> float: ...

    @property
    def switch_loss_weight(self) -> float: ...

    @property
    def zero_centred_loss_weight(self) -> float: ...

    @property
    def mutual_information_loss_weight(self) -> float: ...


def build_routed_expert_sampler(
    mixture: _ExpertMixtureOptions,
    sampler: SamplerSettings,
    *,
    input_dim: int | None,
    router_noisy_topk_flag: bool,
    router_model_config: ConfigBase,
) -> SamplerConfig:
    router_config = RouterConfig(
        input_dim=input_dim,
        num_experts=mixture.num_experts,
        noisy_topk_flag=router_noisy_topk_flag,
        model_config=router_model_config,
    )
    return build_expert_sampler(
        mixture,
        sampler,
        router_config=router_config,
        routing_width=token_routing_width(mixture),
    )


def build_expert_sampler(
    mixture: _ExpertCounts,
    sampler: SamplerSettings,
    *,
    router_config: RouterConfig | None = None,
    routing_width: int | None = None,
) -> SamplerConfig:
    return SamplerConfig(
        top_k=mixture.top_k if routing_width is None else routing_width,
        threshold=sampler.threshold,
        filter_above_threshold=sampler.filter_above_threshold,
        num_topk_samples=sampler.num_topk_samples,
        normalize_probabilities_flag=sampler.normalize_probabilities_flag,
        noisy_topk_flag=sampler.noisy_topk_flag,
        num_experts=mixture.num_experts,
        coefficient_of_variation_loss_weight=sampler.coefficient_of_variation_loss_weight,
        switch_loss_weight=sampler.switch_loss_weight,
        zero_centred_loss_weight=sampler.zero_centred_loss_weight,
        mutual_information_loss_weight=sampler.mutual_information_loss_weight,
        router_config=router_config,
    )


def token_routing_width(options: _ExpertMixtureOptions) -> int:
    if options.expert_option is DenseMixtureOfExpertsConfig:
        return options.num_experts
    if options.expert_option is SparseTopKMixtureOfExpertsConfig:
        return options.top_k
    raise ValueError(f"{options.expert_option} does not use a token sampler.")


def build_expert_mixture(
    options: _ExpertMixtureOptions,
    *,
    input_dim: int | None,
    output_dim: int | None,
    sampler_config: SamplerConfig | None,
    expert_model_config: LayerStackConfig | RecurrentCompositionConfig,
    slots_per_expert: int = 4,
) -> MixtureOfExpertsConfig:
    if options.expert_option is SoftMixtureOfExpertsConfig:
        return SoftMixtureOfExpertsConfig(
            input_dim=input_dim,
            output_dim=output_dim,
            num_experts=options.num_experts,
            expert_model_config=expert_model_config,
            slots_per_expert=slots_per_expert,
            router_config=_slot_scorer(options.num_experts * slots_per_expert),
        )

    token_options = TokenConfigArguments(
        input_dim=input_dim,
        output_dim=output_dim,
        num_experts=options.num_experts,
        compute_expert_mixture_flag=options.compute_expert_mixture_flag,
        weighted_parameters_flag=options.weighted_parameters_flag,
        weighting_position_option=options.weighting_position_option,
        routing_initialization_mode=options.routing_initialization_mode,
        sampler_config=sampler_config,
        expert_model_config=expert_model_config,
    )
    if options.expert_option is DenseMixtureOfExpertsConfig:
        token_options["sampler_config"] = _dense_sampler(
            sampler_config, options.num_experts
        )
        return DenseMixtureOfExpertsConfig(**token_options)
    if options.expert_option is SparseTopKMixtureOfExpertsConfig:
        return SparseTopKMixtureOfExpertsConfig(
            **token_options,
            top_k=options.top_k,
            capacity_factor=options.capacity_factor,
            dropped_token_behavior=options.dropped_token_behavior,
        )
    raise ValueError(f"Unknown expert_option {options.expert_option!r}.")


def _dense_sampler(
    sampler: SamplerConfig | None, num_experts: int
) -> SamplerConfig | None:
    if sampler is None:
        return None
    return replace(
        sampler,
        num_topk_samples=0,
        normalize_probabilities_flag=num_experts > 1
        and sampler.normalize_probabilities_flag,
        coefficient_of_variation_loss_weight=0.0,
        switch_loss_weight=0.0,
        zero_centred_loss_weight=0.0,
        mutual_information_loss_weight=0.0,
    )


def _slot_scorer(num_slots: int) -> RouterConfig:
    return RouterConfig(
        noisy_topk_flag=False,
        model_config=LayerStackConfig(
            hidden_dim=num_slots,
            num_layers=1,
            last_layer_bias_option=LastLayerBiasOptions.DEFAULT,
            apply_output_postprocessing_flag=False,
            layer_config=LayerConfig(
                activation=ActivationOptions.DISABLED,
                layer_norm_position=LayerNormPositionOptions.DISABLED,
                dropout_probability=0.0,
            ),
        ),
    )


class _MemorySettings(Protocol):
    memory_flag: Final[bool]


class _RecurrentSettings(Protocol):
    recurrent_flag: Final[bool]


class _SharedGate(Protocol):
    stack_gate_flag: Final[bool]
    stack_halting_flag: Final[bool]
    shared_gate_config: Final[GateCompositionConfig | None]


class ExpertRouterOptions(Protocol):
    noisy_topk_flag: Final[bool]


class ExpertSettings(Protocol):
    output_dim: Final[int]
    submodule_stack_options: Final[LayerStackSettings]
    dynamic_memory_options: Final[_MemorySettings]
    recurrent_controller_options: Final[_RecurrentSettings]
    expert_dynamic_memory_options: Final[_MemorySettings]
    expert_recurrent_controller_options: Final[_RecurrentSettings]
    router_stack_options: Final[LayerStackSettings]
    sampler_options: Final[SamplerSettings]
    router_options: Final[ExpertRouterOptions]
    stack_options: Final[LayerStackSettings]
    layer_controller_options: Final[_SharedGate]
    expert_stack_options: Final[LayerStackSettings]
    expert_layer_controller_options: Final[_SharedGate]
    mixture_options: Final[_StackMixtureOptions]


class GateBuilder(Protocol):
    def build_gate_config(self) -> GateCompositionConfig | None: ...
    def build_recurrent_gate_config(self) -> GateCompositionConfig | None: ...


class HaltingBuilder(Protocol):
    def build_halting_config(self) -> HaltingConfig | None: ...
    def build_recurrent_halting_config(self) -> HaltingConfig | None: ...


class MemoryBuilder(Protocol):
    def build_memory_config(self) -> DynamicMemoryConfig | None: ...


_Block = TypeVar("_Block", bound=ConfigBase)


class RecurrentBuilder(Protocol):
    def build_config(self, block_config: _Block) -> _Block | RecurrentLayerConfig: ...


class ExpertStackFactory(ABC):
    _gate_type: GateConstructor[GateBuilder]
    _halting_type: HaltingConstructor[HaltingBuilder]
    _memory_type: ExpertMemoryConstructor[MemoryBuilder]
    _recurrent_type: RecurrentConstructor[RecurrentBuilder]

    hidden_dim: int
    gate_config_factory: GateBuilder
    halting_config_factory: HaltingBuilder
    memory_config_factory: MemoryBuilder
    recurrent_config_factory: RecurrentBuilder
    expert_gate_config_factory: GateBuilder
    expert_halting_config_factory: HaltingBuilder
    expert_memory_config_factory: MemoryBuilder
    expert_recurrent_config_factory: RecurrentBuilder

    @property
    @abstractmethod
    def _expert_settings(self) -> ExpertSettings: ...

    @abstractmethod
    def _build_router_model(self) -> ConfigBase: ...

    def _build_sampler_config(
        self, mixture_options: _ExpertMixtureOptions
    ) -> SamplerConfig:
        settings = self._expert_settings
        sampler_options = settings.sampler_options
        router_options = settings.router_options
        router_model = self._build_router_model()
        return build_routed_expert_sampler(
            mixture_options,
            sampler_options,
            input_dim=self.hidden_dim,
            router_noisy_topk_flag=router_options.noisy_topk_flag,
            router_model_config=router_model,
        )

    def _initialize_controllers(self) -> None:
        settings = self._expert_settings
        self.gate_config_factory = self._gate_type(
            layer_controller_options=settings.layer_controller_options,
            recurrent_controller_options=settings.recurrent_controller_options,
            submodule_stack_options=settings.submodule_stack_options,
        )
        self.halting_config_factory = self._halting_type(
            layer_controller_options=settings.layer_controller_options,
            recurrent_controller_options=settings.recurrent_controller_options,
            submodule_stack_options=settings.submodule_stack_options,
            output_dim=settings.output_dim,
        )
        self.memory_config_factory = self._memory_type(
            stack_options=settings.stack_options,
            dynamic_memory_options=settings.dynamic_memory_options,
            submodule_stack_options=settings.submodule_stack_options,
        )
        self.recurrent_config_factory = self._recurrent_type(
            recurrent_controller_options=settings.recurrent_controller_options,
            gate_config_factory=self.gate_config_factory,
            halting_config_factory=self.halting_config_factory,
        )
        self.expert_gate_config_factory = self._gate_type(
            layer_controller_options=settings.expert_layer_controller_options,
            recurrent_controller_options=settings.expert_recurrent_controller_options,
            submodule_stack_options=settings.expert_stack_options,
            recurrent_stack_inherits_gate_stack=False,
        )
        self.expert_halting_config_factory = self._halting_type(
            layer_controller_options=settings.expert_layer_controller_options,
            recurrent_controller_options=settings.expert_recurrent_controller_options,
            submodule_stack_options=settings.expert_stack_options,
            output_dim=settings.expert_stack_options.hidden_dim,
            halting_stack_defaults=settings.expert_stack_options,
            recurrent_stack_inherits_halting_stack=False,
        )
        self.expert_memory_config_factory = self._memory_type(
            stack_options=settings.expert_stack_options,
            dynamic_memory_options=settings.expert_dynamic_memory_options,
            submodule_stack_options=settings.expert_stack_options,
        )
        self.expert_recurrent_config_factory = self._recurrent_type(
            recurrent_controller_options=settings.expert_recurrent_controller_options,
            gate_config_factory=self.expert_gate_config_factory,
            halting_config_factory=self.expert_halting_config_factory,
        )

    def build(self) -> MixtureOfExpertsModelConfig | RecurrentLayerConfig:
        stack_config = self.__build_main_stack()
        model_config = MixtureOfExpertsModelConfig(
            input_dim=self.hidden_dim,
            output_dim=self.hidden_dim,
            stack_config=stack_config,
        )
        return self.recurrent_config_factory.build_config(model_config)

    def __build_main_stack(self) -> LayerStackConfig:
        options = self._expert_settings.stack_options
        controller = self._expert_settings.layer_controller_options
        gate_config = self.gate_config_factory.build_gate_config()
        halting_config = self.halting_config_factory.build_halting_config()
        memory_config = self.memory_config_factory.build_memory_config()
        layer_config = self.__build_mixture_layer(gate_config, halting_config)
        return LayerStackConfig(
            input_dim=options.hidden_dim,
            hidden_dim=options.hidden_dim,
            output_dim=options.hidden_dim,
            num_layers=options.num_layers,
            last_layer_bias_option=options.last_layer_bias_option,
            apply_output_postprocessing_flag=options.apply_output_postprocessing_flag,
            shared_gate_config=controller.shared_gate_config,
            shared_memory_config=memory_config,
            layer_config=layer_config,
        )

    def __build_mixture_layer(
        self,
        gate_config: GateCompositionConfig | None,
        halting_config: HaltingConfig | None,
    ) -> MixtureOfExpertsLayerConfig:
        options = self._expert_settings.stack_options
        residual_config = build_controller_residual(options)
        mixture_config = self.__build_mixture()
        return MixtureOfExpertsLayerConfig(
            activation=options.activation,
            layer_norm_position=options.layer_norm_position,
            normalization=options.normalization,
            residual_config=residual_config,
            dropout_probability=options.dropout_probability,
            gate_config=gate_config,
            halting_config=halting_config,
            layer_model_config=mixture_config,
        ).use_gate_defaults()

    def __build_mixture(self) -> MixtureOfExpertsConfig:
        options = self._expert_settings.mixture_options
        sampler_config = None
        if options.expert_option is not SoftMixtureOfExpertsConfig:
            sampler_config = self._build_sampler_config(options)
        expert_stack = self._build_expert_stack()
        expert_model = self.expert_recurrent_config_factory.build_config(expert_stack)
        return build_expert_mixture(
            options,
            input_dim=self.hidden_dim,
            output_dim=self.hidden_dim,
            sampler_config=sampler_config,
            expert_model_config=expert_model,
            slots_per_expert=options.slots_per_expert,
        )

    def build_attention_experts(
        self,
        attention_option: type[SparseTopKAttentionConfig]
        | type[SoftMixtureAttentionConfig],
        template: SoftMixtureOfExpertsConfig | None,
    ) -> SparseTopKMixtureOfExpertsConfig | SoftMixtureOfExpertsConfig:
        options = self._expert_settings.mixture_options
        expert_model = self.expert_recurrent_config_factory.build_config(
            self._build_expert_stack()
        )
        if attention_option is SoftMixtureAttentionConfig:
            if template is None:
                raise ValueError(
                    "SoftMixtureAttentionConfig requires an attention_soft_moe_config."
                )
            return replace(
                template,
                input_dim=self.hidden_dim,
                output_dim=self.hidden_dim,
                num_experts=options.num_experts
                if template.num_experts is None
                else template.num_experts,
                expert_model_config=expert_model,
            )

        if attention_option is not SparseTopKAttentionConfig or template is not None:
            raise ValueError(
                "Only SoftMixtureAttentionConfig accepts attention_soft_moe_config."
            )
        projection = replace(options, expert_option=SparseTopKMixtureOfExpertsConfig)
        experts = build_expert_mixture(
            projection,
            input_dim=self.hidden_dim,
            output_dim=self.hidden_dim,
            sampler_config=self._build_sampler_config(projection),
            expert_model_config=expert_model,
        )
        if not isinstance(experts, SparseTopKMixtureOfExpertsConfig):
            raise TypeError("Sparse attention requires sparse Top-K experts.")
        return experts

    def _build_expert_stack(self) -> LayerStackConfig:
        options = self._expert_settings.expert_stack_options
        return self._assemble_expert_stack(options)

    def _assemble_expert_stack(
        self,
        options: LayerStackSettings,
        layer_model_config: ConfigBase | EllipsisType = ...,
    ) -> LayerStackConfig:
        controller = self._expert_settings.expert_layer_controller_options
        gate_config = self.expert_gate_config_factory.build_gate_config()
        halting_config = self.expert_halting_config_factory.build_halting_config()
        memory_config = self.expert_memory_config_factory.build_memory_config()
        residual_config = build_controller_residual(options)
        if layer_model_config is ...:
            layer_model_config = LinearLayerConfig(bias_flag=options.bias_flag)
        layer_config = build_controller_layer(
            options,
            layer_model_config,
            residual_config,
            gate_config=gate_config,
            halting_config=halting_config,
        )
        return LayerStackConfig(
            hidden_dim=options.hidden_dim,
            num_layers=options.num_layers,
            last_layer_bias_option=options.last_layer_bias_option,
            apply_output_postprocessing_flag=options.apply_output_postprocessing_flag,
            shared_gate_config=controller.shared_gate_config,
            shared_memory_config=memory_config,
            layer_config=layer_config,
        )
