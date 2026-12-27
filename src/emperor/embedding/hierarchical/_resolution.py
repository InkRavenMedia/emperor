from __future__ import annotations

from typing import TYPE_CHECKING, cast

from emperor.experts import MixtureOfExpertsModelConfig
from emperor.layers import LayerStackConfig

from ._stack_validation import ByteStackValidator

if TYPE_CHECKING:
    from typing import Protocol

    from emperor.config import ConfigBase

    class _BoundedAttention(Protocol):
        batch_size: int


class ByteStackResolutionMixin:
    VALIDATOR = ByteStackValidator

    @classmethod
    def _resolve_dimension(
        cls, config: object, name: str, expected: int | None, path: str
    ) -> None:
        cls.VALIDATOR.validate_dimension_field(config, name, path)
        value = getattr(config, name)
        if value is None:
            setattr(config, name, expected)
        else:
            cls.VALIDATOR.validate_dimension_value(value, name, expected, path)

    @classmethod
    def _resolve_positions(
        cls,
        position: ConfigBase | None,
        stack: ConfigBase | None,
        role: str,
        embedding_dim: int | None,
        max_token_bytes: int | None,
    ) -> None:
        if position is None:
            cls.VALIDATOR.validate_rotary_positions(stack, role)
            return
        cls.VALIDATOR.validate_position_type(position)
        cls._resolve_dimension(
            position, "embedding_dim", embedding_dim, "byte_position_config"
        )
        cls.VALIDATOR.validate_position_capacity(position, max_token_bytes)

    @classmethod
    def _resolve_projection(
        cls,
        projection: ConfigBase | None,
        input_dim: int | None,
        output_dim: int | None,
        path: str,
    ) -> None:
        cls.VALIDATOR.validate_projection(projection, path)
        cls._resolve_dimension(projection, "input_dim", input_dim, path)
        cls._resolve_dimension(projection, "output_dim", output_dim, path)
        if (
            isinstance(projection, MixtureOfExpertsModelConfig)
            and projection.stack_config is not None
        ):
            cls._resolve_dimension(
                projection.stack_config, "input_dim", input_dim, f"{path}.stack_config"
            )
            cls._resolve_dimension(
                projection.stack_config,
                "output_dim",
                output_dim,
                f"{path}.stack_config",
            )

    @classmethod
    def _resolve_stack_dimensions(
        cls, stack: object, embedding_dim: int | None, path: str
    ) -> None:
        for name in ("input_dim", "output_dim"):
            cls._resolve_dimension(stack, name, embedding_dim, path)
        if isinstance(stack, LayerStackConfig):
            cls._resolve_dimension(stack, "hidden_dim", embedding_dim, path)

    @classmethod
    def _resolve_attention_dimensions(
        cls,
        attention: ConfigBase,
        path: str,
        embedding_dim: int | None,
        max_token_bytes: int | None,
    ) -> int:
        cls._resolve_dimension(attention, "embedding_dim", embedding_dim, path)
        batch_size = cast("_BoundedAttention", attention).batch_size
        cls.VALIDATOR.validate_attention_capacity(
            attention, batch_size, path, max_token_bytes
        )
        return batch_size
