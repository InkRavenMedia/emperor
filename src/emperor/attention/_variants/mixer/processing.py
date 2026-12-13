"""Configure and execute token-axis models through their sequence interface."""

from dataclasses import replace
from typing import TYPE_CHECKING, Protocol, TypeVar, cast

from torch import Tensor

from emperor._validation import _adaptive_grouping_configs
from emperor.attention._variants.mixer.validation import MixerAttentionValidator
from emperor.config import ConfigBase
from emperor.nn import Module

if TYPE_CHECKING:
    from emperor.attention._variants.mixer.config import MixerAttentionConfig
    from emperor.augmentations.adaptive_parameters import (
        AdaptiveParameterAugmentationConfig,
        GroupingConfig,
    )
    from emperor.layers import LayerStackConfig, LayerState

    class _SequenceModel(Protocol):
        def forward_sequence(self, hidden: Tensor) -> LayerState: ...


_Config = TypeVar("_Config", bound=ConfigBase)


class MixerProcessor(Module):
    def __init__(
        self,
        cfg: "MixerAttentionConfig",
        validator: type[MixerAttentionValidator],
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.VALIDATOR = validator
        self.sequence_length = cast(int, self.cfg.sequence_length)
        self.memory_sequence_length = self.__calculate_memory_sequence_length()
        self.mixing_sequence_length = self.sequence_length + self.memory_sequence_length
        self.mixing_model = self.__build_mixing_model()

    def __calculate_memory_sequence_length(self) -> int:
        source_memory_config = self.cfg.source_memory_config
        if source_memory_config is None:
            return 0
        return source_memory_config.source_memory_length(self.sequence_length)

    def __build_mixing_model(self) -> "_SequenceModel":
        model_config = cast(ConfigBase, self.cfg.mixing_model_config)
        mixing_config = self.__prepare_model_config(model_config)
        # Replacing grouping clears recurrent slot layout. Mixer rows are embedding channels.
        for _, config in _adaptive_grouping_configs(
            mixing_config, root="MixerAttention.mixing_model"
        ):
            augmentation = cast("AdaptiveParameterAugmentationConfig", config)
            grouping = cast("GroupingConfig", augmentation.grouping_config)
            augmentation.grouping_config = replace(grouping)
        return cast("_SequenceModel", mixing_config.build())

    def __prepare_model_config(self, config: _Config) -> _Config:
        from emperor.experts import MixtureOfExpertsModelConfig
        from emperor.layers import RecurrentCompositionConfig

        overrides = self._resolve_config_overrides(
            config,
            input_dim=self.mixing_sequence_length,
            output_dim=self.mixing_sequence_length,
        )
        mixing_config = cast(_Config, self._override_config(config, overrides))
        if isinstance(mixing_config, MixtureOfExpertsModelConfig):
            stack = cast("LayerStackConfig", mixing_config.stack_config)
            mixing_config.stack_config = self.__prepare_model_config(stack)
        elif isinstance(mixing_config, RecurrentCompositionConfig):
            mixing_config._map_transition_configs(self.__prepare_model_config)
        return mixing_config

    def compute_mixing(
        self,
        token_axis_vectors: Tensor,
    ) -> tuple[Tensor, Tensor | None]:
        mixing_state = self.mixing_model.forward_sequence(token_axis_vectors)
        self.VALIDATOR.validate_mixing_state(mixing_state, token_axis_vectors)
        return mixing_state.hidden, mixing_state.loss
