from typing import cast

from emperor.layers._composition.recurrent.config import RecurrentLayerConfig
from emperor.layers._composition.recurrent.validation.reasoning import (
    ReasoningValidator,
)
from emperor.layers._composition.recurrent.variants.multi_rate.config import (
    MultiRateRecurrentConfig,
)


class MultiRateValidator(ReasoningValidator):
    SUPPORTS_CAUSAL = True
    CONFIG = MultiRateRecurrentConfig
    OPTIONAL_FIELDS = {*ReasoningValidator.OPTIONAL_FIELDS, "slow_readout_threshold"}

    @classmethod
    def _validate_reasoning(cls, cfg: RecurrentLayerConfig) -> None:
        config = cast(MultiRateRecurrentConfig, cfg)
        if config.output_dim is None or config.output_dim < 2:
            raise ValueError("Multi-rate recurrence requires at least two channels.")
        cls._validate_initialization_standard_deviation(
            config.initialization_standard_deviation
        )
        cls.validate_finite("minimum_rate", config.minimum_rate)
        minimum_rate = cast(float, config.minimum_rate)
        if not 0 < minimum_rate <= 1:
            raise ValueError("minimum_rate must be in (0, 1].")
        cutoff = config.slow_readout_threshold
        if cutoff is not None:
            cls.validate_finite("slow_readout_threshold", cutoff)
            if not minimum_rate <= cutoff <= 1:
                raise ValueError("slow_readout_threshold must be in [minimum_rate, 1].")
        cls.validate_finite("jitter_factor", config.jitter_factor)
        if cast(float, config.jitter_factor) < 1:
            raise ValueError("jitter_factor must be at least one.")
        cls.validate_finite("rms_epsilon", config.rms_epsilon)
        if cast(float, config.rms_epsilon) <= 0:
            raise ValueError("rms_epsilon must be positive.")
