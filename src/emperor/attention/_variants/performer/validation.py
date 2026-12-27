from math import exp
from typing import TYPE_CHECKING, cast

import torch

from emperor.attention._variants.linear_attention.validation import (
    LinearAttentionValidator,
)

if TYPE_CHECKING:
    from emperor.attention._base import MultiHeadAttentionAbstract
    from emperor.attention._config import PerformerAttentionConfig


class PerformerAttentionValidator(LinearAttentionValidator):
    OPTIONAL_FIELDS = LinearAttentionValidator.OPTIONAL_FIELDS | {
        "feature_count",
        "feature_seed",
        "feature_epsilon",
    }

    @classmethod
    def validate(cls, model: "MultiHeadAttentionAbstract") -> None:
        super().validate(model)
        cfg = cast("PerformerAttentionConfig", model.cfg)
        count = cfg.feature_count
        if count is not None and (type(count) is not int or count < 1):
            raise ValueError("feature_count must be a positive integer.")
        seed = cfg.feature_seed
        if seed is not None and (type(seed) is not int or not 0 <= seed < 2**32):
            raise ValueError("feature_seed must be an unsigned 32-bit integer.")
        floor = cfg.feature_epsilon
        if floor is not None and (
            type(floor) not in (int, float)
            or (floor != 0 and not torch.finfo(torch.float32).tiny <= floor <= exp(40))
        ):
            raise ValueError(
                "feature_epsilon must be zero or a positive normal FP32 number at most exp(40)."
            )
