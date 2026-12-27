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

from ._validation.reference import (
    ExitIdentityValidator,
    ExitReferenceValidator,
    ReferenceRunValidator,
)
from .prediction import PredictionHistory


@dataclass(frozen=True)
class ExitIdentity:
    VALIDATOR = ExitIdentityValidator

    checkpoint: str
    classes: tuple[str, ...]
    preprocessing: str
    cap: int

    def __post_init__(self) -> None:
        self.VALIDATOR.validate_reference_identity(self)

    @classmethod
    def capture(
        cls, model: nn.Module, classes: tuple[str, ...], preprocessing: str, cap: int
    ) -> ExitIdentity:
        cls.VALIDATOR.validate_evaluation_model(model, classes)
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

    @classmethod
    def validate_ids(cls, ids: tuple[str, ...]) -> None:
        cls.VALIDATOR.validate_ids(ids)

    def labeled(self, ids: tuple[str, ...], logits: Tensor, labels: Tensor) -> Tensor:
        self.validate_ids(ids)
        self.VALIDATOR.validate_labeled_samples(self, ids, logits, labels)
        return PredictionHistory.distribution(logits.detach())


class ReferenceRun(ABC):
    VALIDATOR = ReferenceRunValidator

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
        self.VALIDATOR.validate_entry(self, owner, hidden, cap)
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
    VALIDATOR = ExitReferenceValidator

    identity: ExitIdentity
    ids: tuple[str, ...]

    def __post_init__(self) -> None:
        self.identity.validate_ids(self.ids)

    def start(self, identity: ExitIdentity, query_ids: tuple[str, ...]) -> _Run:
        self.VALIDATOR.validate_query_identity(
            identity, self.identity, query_ids, self.ids
        )
        return self._start(len(query_ids))

    @abstractmethod
    def _start(self, size: int) -> _Run: ...

    @contextmanager
    def bind(
        self, model: nn.Module, identity: ExitIdentity, query_ids: tuple[str, ...]
    ) -> Generator[_Run, None, None]:
        self.VALIDATOR.validate_exclusive_binding(ReferenceRun.current.get())
        captured = ExitIdentity.capture(
            model, identity.classes, identity.preprocessing, identity.cap
        )
        self.VALIDATOR.validate_checkpoint_identity(identity, captured)
        run = self.start(identity, query_ids)
        run.owner_ids = {id(module) for module in model.modules()}
        token = ReferenceRun.current.set(run)
        try:
            yield run
            self.VALIDATOR.validate_complete_trajectory(run)
        finally:
            ReferenceRun.current.reset(token)
