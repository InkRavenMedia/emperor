"""A named tensor ready for adaptive parameter monitor emission."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from torch import Tensor


@dataclass(frozen=True)
class _MonitorMetric:
    suffix: str
    value: Tensor
