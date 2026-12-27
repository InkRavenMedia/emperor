from typing import TYPE_CHECKING, cast

import torch

from emperor.attention._validation import SummaryAttentionValidator

if TYPE_CHECKING:
    from emperor.attention._base import MultiHeadAttentionAbstract
    from emperor.attention._config import LinearAttentionConfig


class LinearAttentionValidator(SummaryAttentionValidator):
    OPTIONAL_FIELDS = SummaryAttentionValidator.OPTIONAL_FIELDS | {
        "epsilon",
        "chunk_size",
    }

    @classmethod
    def validate(cls, model: "MultiHeadAttentionAbstract") -> None:
        super().validate(model)
        cfg = cast("LinearAttentionConfig", model.cfg)
        epsilon = cfg.epsilon
        dtype = torch.float64 if model.target_dtype == torch.float64 else torch.float32
        limits = torch.finfo(dtype)
        if epsilon is not None and (
            type(epsilon) not in (int, float)
            or not limits.tiny <= epsilon <= limits.max
        ):
            raise ValueError(
                f"epsilon must be a positive normal finite number in {dtype}."
            )
        size = cfg.chunk_size
        if size is not None and (type(size) is not int or size <= 0):
            raise ValueError("chunk_size must be a positive integer.")
