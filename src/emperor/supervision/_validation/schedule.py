from __future__ import annotations


class EventValidator:
    @staticmethod
    def validate_weight_count(length: int, index: int, identity: str) -> None:
        if index > length:
            raise ValueError(
                f"{identity} has {length} event weights but reached update {index}."
            )
