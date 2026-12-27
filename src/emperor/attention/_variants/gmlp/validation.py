import math
from typing import TYPE_CHECKING, cast

import torch

from emperor.attention._token_validation import LearnedTokenMixerValidator

if TYPE_CHECKING:
    from emperor.attention._config import GMLPMixerConfig
    from emperor.attention._token_mixer import TokenMixer


class GMLPMixerValidator(LearnedTokenMixerValidator):
    OPTIONAL_FIELDS = LearnedTokenMixerValidator.OPTIONAL_FIELDS | {
        "hidden_dim",
        "gate_init_std",
        "norm_epsilon",
    }

    @classmethod
    def validate(cls, model: "TokenMixer") -> None:
        cfg = cast("GMLPMixerConfig", model.cfg)
        if cfg.hidden_dim is not None and (
            type(cfg.hidden_dim) is not int or cfg.hidden_dim <= 0
        ):
            raise ValueError("hidden_dim must be a positive integer.")
        super().validate(model)

        initial = torch.get_default_dtype()
        dtype = cfg.target_dtype or initial
        storage_max = torch.finfo(dtype).max
        # Parameters are first initialized in the default dtype, then converted.
        max_variance = min(storage_max, torch.finfo(initial).max)
        scale = cfg.gate_init_std
        if scale is not None and (
            type(scale) not in (int, float) or not 0 <= scale <= math.sqrt(max_variance)
        ):
            raise ValueError(
                "gate_init_std must be nonnegative with representable initial variance."
            )

        epsilon = cfg.norm_epsilon
        limits = torch.finfo(torch.float64 if dtype == torch.float64 else torch.float32)
        # For a constant gate the saved inverse deviation is 1 / sqrt(epsilon).
        minimum = max(limits.tiny, (1 / storage_max) ** 2)
        if epsilon is not None and (
            type(epsilon) not in (int, float) or not minimum <= epsilon <= limits.max
        ):
            raise ValueError(
                "norm_epsilon must be positive and finite with representable inverse deviation."
            )
