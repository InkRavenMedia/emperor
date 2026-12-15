from __future__ import annotations

import hashlib
from abc import ABC, abstractmethod
from collections.abc import Callable, Generator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import ClassVar, Generic, TypeVar

import torch
from torch import Tensor, nn

from .prediction import PredictionHistory


@dataclass(frozen=True)
class ExitIdentity:
    checkpoint: str
    classes: tuple[str, ...]
    preprocessing: str
    cap: int

    def __post_init__(self) -> None:
        if (
            not all(
                type(s) is str and s.strip()
                for s in (self.checkpoint, self.preprocessing)
            )
            or type(self.cap) is not int
            or self.cap < 1
        ):
            raise ValueError(
                "A checkpoint, preprocessing identity and positive cap are required."
            )
        if (
            type(self.classes) is not tuple
            or len(self.classes) < 2
            or not all(type(name) is str and name.strip() for name in self.classes)
            or len(set(self.classes)) != len(self.classes)
        ):
            raise ValueError("Expected distinct ordered classes.")

    @classmethod
    def capture(
        cls, model: nn.Module, classes: tuple[str, ...], preprocessing: str, cap: int
    ) -> ExitIdentity:
        if any(module.training for module in model.modules()):
            raise ValueError("Reference inference requires evaluation mode.")
        width = getattr(
            model,
            "num_classes",
            getattr(getattr(model, "cfg", None), "output_dim", None),
        )
        if width is not None and width != len(classes):
            raise ValueError("Class count differs from the model output width.")
        digest = hashlib.sha256(
            repr((type(model), getattr(model, "cfg", None))).encode()
        )
        for name, value in model.state_dict().items():
            digest.update(name.encode())
            if isinstance(value, Tensor):
                digest.update(str((value.shape, value.dtype)).encode())
                digest.update(
                    value.detach()
                    .cpu()
                    .contiguous()
                    .reshape(-1)
                    .view(torch.uint8)
                    .numpy()
                    .tobytes()
                )
            else:
                digest.update(repr(value).encode())
        return cls(digest.hexdigest(), classes, preprocessing, cap)

    @staticmethod
    def validate_ids(ids: tuple[str, ...]) -> None:
        if (
            not ids
            or type(ids) is not tuple
            or len(set(ids)) != len(ids)
            or not all(type(item) is str and item.strip() for item in ids)
        ):
            raise ValueError("Expected unique nonempty sample identifiers.")

    def labeled(self, ids: tuple[str, ...], logits: Tensor, labels: Tensor) -> Tensor:
        self.validate_ids(ids)
        if (
            logits.shape != (len(ids), self.cap, len(self.classes))
            or labels.shape != (len(ids),)
            or labels.dtype != torch.long
            or labels.device != logits.device
        ):
            raise ValueError(
                "Expected aligned [sample, depth, class] logits and one label per sample."
            )
        if (labels < 0).any() or (labels >= len(self.classes)).any():
            raise ValueError("Labels must index the declared classes.")
        return PredictionHistory.distribution(logits.detach())


class ReferenceRun(ABC):
    current: ClassVar[ContextVar[ReferenceRun | None]] = ContextVar(
        "emperor_reference_run", default=None
    )
    needs_final = True

    def __init__(self, identity: ExitIdentity, size: int) -> None:
        self.identity = identity
        self.size = size
        self.owner_ids: set[int] = set()
        self.entered = False
        self.step: int = 0
        self.depths = torch.zeros(size, dtype=torch.long)

    def enter(self, owner: nn.Module, hidden: Tensor, cap: int) -> None:
        if (
            id(owner) not in self.owner_ids
            or self.entered
            or hidden.size(0) != self.size
            or cap != self.identity.cap
        ):
            raise ValueError("Incompatible reference model, batch or depth schedule.")
        self.entered = True

    @abstractmethod
    def update(
        self,
        hidden: Tensor,
        active: Tensor,
        padding: Tensor | None,
        readout: Callable[[Tensor, Tensor | None], Tensor],
    ) -> Tensor: ...


_Run = TypeVar("_Run", bound=ReferenceRun)


@dataclass(frozen=True)
class ExitReference(ABC, Generic[_Run]):
    identity: ExitIdentity
    ids: tuple[str, ...]

    def __post_init__(self) -> None:
        self.identity.validate_ids(self.ids)

    def start(self, identity: ExitIdentity, query_ids: tuple[str, ...]) -> _Run:
        if identity != self.identity:
            raise ValueError("Incompatible or stale exit reference.")
        identity.validate_ids(query_ids)
        if not set(query_ids).isdisjoint(self.ids):
            raise ValueError("Query and reference samples must be disjoint.")
        return self._start(len(query_ids))

    @abstractmethod
    def _start(self, size: int) -> _Run: ...

    @contextmanager
    def bind(
        self, model: nn.Module, identity: ExitIdentity, query_ids: tuple[str, ...]
    ) -> Generator[_Run, None, None]:
        if ReferenceRun.current.get() is not None:
            raise ValueError("Nested exit references are unsupported.")
        if identity != ExitIdentity.capture(
            model, identity.classes, identity.preprocessing, identity.cap
        ):
            raise ValueError("Incompatible or stale model checkpoint.")
        run = self.start(identity, query_ids)
        run.owner_ids = {id(module) for module in model.modules()}
        token = ReferenceRun.current.set(run)
        try:
            yield run
            if not run.entered or not run.depths.all():
                raise ValueError(
                    "Incomplete trajectory or escape before the selected exit."
                )
        finally:
            ReferenceRun.current.reset(token)
