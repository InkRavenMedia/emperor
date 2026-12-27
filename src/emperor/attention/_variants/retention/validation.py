from typing import TYPE_CHECKING, cast

from emperor.attention._ops.recurrent_validation import RecurrentMixerValidator

if TYPE_CHECKING:
    from emperor.attention._config import RetentionConfig
    from emperor.attention._token_mixer import TokenMixer


class RetentionValidator(RecurrentMixerValidator):
    OPTIONAL_FIELDS = RecurrentMixerValidator.OPTIONAL_FIELDS | {"decays"}

    @classmethod
    def validate(cls, model: "TokenMixer") -> None:
        super().validate(model)
        cfg = cast("RetentionConfig", model.cfg)
        if cfg.decays is not None and (
            type(cfg.decays) is not tuple
            or len(cfg.decays) != cfg.num_heads
            or any(
                type(rate) not in (float, int) or not 0 <= rate <= 1
                for rate in cfg.decays
            )
        ):
            raise ValueError("decays must be a tuple of one value in [0, 1] per head.")
