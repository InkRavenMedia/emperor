"""Validate the containers exchanged with PyTorch and Lightning."""

from collections.abc import Mapping
from typing import TypeAlias, TypeGuard, cast

StateRecord: TypeAlias = dict[str, object]


class OptimizerStateSchema:
    """Narrow optimizer and scheduler checkpoint values before mutation."""

    @staticmethod
    def is_state_record(value: object) -> TypeGuard[StateRecord]:
        return isinstance(value, dict) and all(
            isinstance(key, str) for key in cast(Mapping[object, object], value)
        )

    @staticmethod
    def is_list(value: object) -> TypeGuard[list[object]]:
        return isinstance(value, list)

    @classmethod
    def is_record_list(cls, value: object) -> TypeGuard[list[StateRecord]]:
        return cls.is_list(value) and all(cls.is_state_record(item) for item in value)

    @classmethod
    def is_name_list(cls, value: object) -> TypeGuard[list[str]]:
        return cls.is_list(value) and all(isinstance(item, str) for item in value)
