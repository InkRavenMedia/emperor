from typing import TYPE_CHECKING, cast

import torch
from torch import Tensor

from emperor.attention._token_validation import LearnedTokenMixerValidator

if TYPE_CHECKING:
    from emperor.attention._config import MambaMixerConfig
    from emperor.attention._token_mixer import TokenMixer
    from emperor.attention._variants.mamba.layer import MambaMixer


class MambaMixerValidator(LearnedTokenMixerValidator):
    PROJECTION_ROLES = ("input", "selection", "step", "output")
    OPTIONAL_FIELDS = LearnedTokenMixerValidator.OPTIONAL_FIELDS | {
        "selection_model_config",
        "step_model_config",
        "hidden_dim",
        "state_dim",
        "kernel_size",
        "time_rank",
        "chunk_size",
    }

    @classmethod
    def validate(cls, model: "TokenMixer") -> None:
        cfg = cast("MambaMixerConfig", model.cfg)
        for name, value in (
            ("embedding_dim", cfg.embedding_dim),
            ("hidden_dim", cfg.hidden_dim),
            ("state_dim", cfg.state_dim),
            ("kernel_size", cfg.kernel_size),
            ("time_rank", cfg.time_rank),
            ("chunk_size", cfg.chunk_size),
        ):
            if (value is not None or name == "embedding_dim") and (
                type(value) is not int or value < 1
            ):
                raise ValueError(f"{name} must be a positive integer.")
        super().validate(model)
        if not model.causal_attention_mask_flag:
            raise ValueError("Mamba requires causal_attention_mask_flag=True.")

    @classmethod
    def validate_chunk(
        cls,
        model: "MambaMixer",
        x: Tensor,
        tokens: Tensor,
        state: object,
        reset_mask: object,
    ) -> None:
        if state is not None:
            if (
                not isinstance(state, tuple)
                or len(cast(tuple[object, ...], state)) != 2
            ):
                raise ValueError(
                    "Mamba state must be a tuple of (convolution, scan) tensors."
                )
            entries = cast(tuple[object, object], state)
            batch = tokens.size(0)
            dtype = model.state_dtype(tokens)
            cls.validate_cache(
                "convolution",
                entries[0],
                (batch, model.hidden_dim, model.kernel_size - 1),
                dtype,
                x.device,
            )
            cls.validate_cache(
                "scan",
                entries[1],
                (batch, model.hidden_dim, model.state_dim),
                dtype,
                x.device,
            )
        shape = x.shape[:-1] if x.ndim == 2 else tokens.shape[:2]
        if reset_mask is not None and (
            not isinstance(reset_mask, Tensor)
            or reset_mask.shape != shape
            or reset_mask.dtype != torch.bool
            or reset_mask.device != x.device
        ):
            raise ValueError(
                f"reset_mask must be Boolean with shape {tuple(shape)} on the input device."
            )

    @staticmethod
    def validate_cache(
        name: str,
        tensor: object,
        shape: tuple[int, int, int],
        dtype: torch.dtype,
        device: torch.device,
    ) -> None:
        if (
            not isinstance(tensor, Tensor)
            or tensor.shape != shape
            or tensor.dtype != dtype
            or tensor.device != device
        ):
            raise ValueError(
                f"{name} state must have shape {shape}, dtype {dtype} and device {device}."
            )
