"""Validate the containers exchanged with PyTorch and Lightning."""

from collections.abc import Mapping
from typing import TypeAlias, TypeGuard, cast

StateRecord: TypeAlias = dict[str, object]


def is_state_record(value: object) -> TypeGuard[StateRecord]:
    return isinstance(value, dict) and all(
        isinstance(key, str) for key in cast(Mapping[object, object], value)
    )


def is_list(value: object) -> TypeGuard[list[object]]:
    return isinstance(value, list)


def is_record_list(value: object) -> TypeGuard[list[StateRecord]]:
    return is_list(value) and all(is_state_record(item) for item in value)


def is_name_list(value: object) -> TypeGuard[list[str]]:
    return is_list(value) and all(isinstance(item, str) for item in value)
