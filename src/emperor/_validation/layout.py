from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar, cast

if TYPE_CHECKING:
    from torch import Tensor


class RecurrentSlotLayoutValidator:
    @staticmethod
    def validate_batch_axis(batch_first: bool | None) -> None:
        if batch_first is None:
            raise ValueError(
                "Recurrent compression requires batch_first_flag or an explicit "
                "enclosing layout when the batch axis cannot be determined."
            )


@dataclass(frozen=True, slots=True)
class RecurrentSlotLayout:
    VALIDATOR = RecurrentSlotLayoutValidator

    length: int
    batch_first: bool | None
    position_ids: Tensor | None = None

    _active: ClassVar[ContextVar[RecurrentSlotLayout | None]] = ContextVar(
        "recurrent_slot_layout", default=None
    )

    @classmethod
    @contextmanager
    def bind(
        cls,
        length: int,
        *,
        batch_first: bool | None = None,
        position_ids: Tensor | None = None,
    ) -> Generator[None, None, None]:
        token = cls._active.set(cls(length, batch_first, position_ids))
        try:
            yield
        finally:
            cls._active.reset(token)

    @classmethod
    def current_length(cls) -> int | None:
        layout = cls._active.get()
        return layout.length if layout is not None else None

    @classmethod
    def current_batch_first(cls) -> bool | None:
        layout = cls._active.get()
        return layout.batch_first if layout is not None else None

    @classmethod
    def current_positions(cls) -> Tensor | None:
        layout = cls._active.get()
        return layout.position_ids if layout is not None else None

    @classmethod
    def resolve_batch_first(
        cls, hidden: Tensor, explicit: bool | None, batch_size: int | None
    ) -> bool:
        if hidden.ndim != 3:
            return False
        if explicit is not None:
            return explicit
        batch_first = cls.current_batch_first()
        if batch_first is not None:
            return batch_first
        if batch_size is not None:
            rows_fit = hidden.size(0) <= batch_size
            columns_fit = hidden.size(1) <= batch_size
            if rows_fit != columns_fit:
                batch_first = rows_fit
        cls.VALIDATOR.validate_batch_axis(batch_first)
        return cast(bool, batch_first)
