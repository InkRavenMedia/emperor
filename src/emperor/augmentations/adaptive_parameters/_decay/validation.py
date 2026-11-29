import math
from typing import TYPE_CHECKING, ClassVar

from emperor._validation import ValidatorBase

if TYPE_CHECKING:
    from .config import DecayConfig


class DecayValidator(ValidatorBase):
    MAX_RATE: ClassVar[float | None] = None

    @classmethod
    def validate_config(cls, cfg: "DecayConfig") -> None:
        cls.validate_field_types(cfg)
        config_name = type(cfg).__name__
        decay_rate = cfg.decay_rate
        if decay_rate is not None and not math.isfinite(decay_rate):
            raise ValueError(
                f"decay_rate must be finite for {config_name}, received {decay_rate!r}."
            )
        if decay_rate is None or decay_rate <= 0.0:
            raise ValueError(
                f"decay_rate must be greater than 0.0 for {config_name}, "
                f"received {decay_rate!r}."
            )
        if cls.MAX_RATE is not None and decay_rate >= cls.MAX_RATE:
            raise ValueError(
                f"decay_rate must be less than {cls.MAX_RATE} for {config_name}, "
                f"received {decay_rate!r}."
            )
        decay_warmup_batches = cfg.decay_warmup_batches
        if decay_warmup_batches is not None and decay_warmup_batches < 0:
            raise ValueError(
                f"decay_warmup_batches must be >= 0, received {decay_warmup_batches!r}."
            )


class BoundedDecayValidator(DecayValidator):
    MAX_RATE = 1.0
