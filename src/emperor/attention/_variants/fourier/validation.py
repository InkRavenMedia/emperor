from typing import TYPE_CHECKING, cast

from emperor.attention._config import FourierMixerConfig
from emperor.attention._token_validation import TokenMixerValidator

if TYPE_CHECKING:
    from emperor.attention._config import TokenMixerConfig
    from emperor.attention._token_mixer import TokenMixer


class FourierMixerValidator(TokenMixerValidator):
    OPTIONAL_FIELDS = TokenMixerValidator.OPTIONAL_FIELDS | {"fft_norm"}

    @classmethod
    def validate_config(cls, config: "TokenMixerConfig") -> None:
        super().validate_config(config)
        if config.causal_attention_mask_flag:
            raise ValueError(
                "A global Fourier transform cannot provide causal attention."
            )
        norm = cast(FourierMixerConfig, config).fft_norm
        if norm is not None and (
            type(norm) is not str or norm not in ("backward", "ortho", "forward")
        ):
            raise ValueError("fft_norm must be backward, ortho or forward.")

    @classmethod
    def validate_length(cls, model: "TokenMixer", length: int) -> None:
        super().validate_length(model, length)
        if length != model.sequence_length:
            raise ValueError(
                f"Fourier mixing requires an exact physical sequence_length of {model.sequence_length}."
            )
