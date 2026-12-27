from collections.abc import Mapping, Sequence
from typing import TypeAlias, TypeGuard, cast

StateRecord: TypeAlias = dict[str, object]


class OptimizerStateSchema:
    LAYOUT_VERSION = 1
    ROLE_SYNC_POLICY = "role"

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
    def is_optimizer_state_sequence(
        cls, value: object
    ) -> TypeGuard[list[StateRecord] | tuple[StateRecord, ...]]:
        return isinstance(value, (list, tuple)) and all(
            cls.is_state_record(item) for item in cast(Sequence[object], value)
        )

    @classmethod
    def is_name_list(cls, value: object) -> TypeGuard[list[str]]:
        return cls.is_list(value) and all(isinstance(item, str) for item in value)
