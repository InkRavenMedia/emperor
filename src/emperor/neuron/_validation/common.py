from typing import TYPE_CHECKING, Protocol, cast

from torch import Tensor

from emperor.config import ConfigBase

if TYPE_CHECKING:

    class _ConfigValidator(Protocol):
        def validate_config(self, config: ConfigBase, /) -> None: ...

    class _ConfiguredOwner(Protocol):
        VALIDATOR: _ConfigValidator


class NeuronValidationMixin:
    @staticmethod
    def validate_child_config(owner: type, config: ConfigBase) -> None:
        cast("_ConfiguredOwner", owner).VALIDATOR.validate_config(config)

    @staticmethod
    def validate_config_types(
        cfg: object, overrides: object, expected: type[ConfigBase]
    ) -> None:
        if not isinstance(cfg, expected):
            raise TypeError(
                f"cfg must be {expected.__name__}, received {type(cfg).__name__}."
            )
        if overrides is not None and not isinstance(overrides, expected):
            raise TypeError(
                f"overrides must be {expected.__name__} or None, received "
                f"{type(overrides).__name__}."
            )

    @staticmethod
    def validate_integer(name: str, value: object) -> None:
        if not isinstance(value, int) or isinstance(value, bool):
            raise TypeError(
                f"{name} must be an integer, received {type(value).__name__}."
            )

    @classmethod
    def validate_positive_integer(cls, name: str, value: object) -> None:
        cls.validate_integer(name, value)
        if cast(int, value) <= 0:
            raise ValueError(f"{name} must be a positive integer, received {value!r}.")

    @staticmethod
    def validate_tensor_rank(name: str, value: object, rank: int) -> None:
        if not isinstance(value, Tensor):
            raise TypeError(
                f"{name} must be a Tensor, received {type(value).__name__}."
            )
        if value.dim() != rank:
            raise ValueError(
                f"{name} must be a {rank}D tensor, received a "
                f"{value.dim()}D tensor with shape {tuple(value.shape)}."
            )

    @staticmethod
    def validate_sequence_state(name: str, state: object) -> None:
        from emperor.transformer import (
            TransformerDecoderLayerState,
            TransformerEncoderLayerState,
        )

        if not isinstance(
            state, (TransformerEncoderLayerState, TransformerDecoderLayerState)
        ):
            raise TypeError(
                f"{name} must be a Tensor, received {type(state).__name__}."
            )
