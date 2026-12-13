"""The logical sequence axes in the current recurrent compression scope."""

from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar

if TYPE_CHECKING:
    from torch import Tensor


@dataclass(frozen=True, slots=True)
class RecurrentSlotLayout:
    length: int
    batch_first: bool | None

    _active: ClassVar[ContextVar[RecurrentSlotLayout | None]] = ContextVar(
        "recurrent_slot_layout", default=None
    )

    @classmethod
    @contextmanager
    def bind(
        cls, length: int, *, batch_first: bool | None = None
    ) -> Generator[None, None, None]:
        token = cls._active.set(cls(length, batch_first))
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
    def resolve_batch_first(
        cls, hidden: Tensor, explicit: bool | None, batch_size: int | None
    ) -> bool:
        if hidden.ndim != 3:
            return False
        if explicit is not None:
            return explicit
        # Keep the enclosing layout when slots or padding buckets change either axis.
        batch_first = cls.current_batch_first()
        if batch_first is not None:
            return batch_first
        # A configured batch size is an upper bound. Only one axis may satisfy it
        # if compression is to infer the layout without mixing different samples.
        if batch_size is not None:
            rows_fit = hidden.size(0) <= batch_size
            columns_fit = hidden.size(1) <= batch_size
            if rows_fit != columns_fit:
                return rows_fit
        raise ValueError(
            "Recurrent compression requires batch_first_flag or an explicit "
            "enclosing layout when the batch axis cannot be determined."
        )
