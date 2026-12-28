"""Recover position identities after dense or padding-compacted projections."""

from dataclasses import dataclass

from torch import Tensor

from emperor.supervision._validation.local import LocalValidator


@dataclass(frozen=True)
class ProjectionLayout:
    VALIDATOR = LocalValidator
    rows: int
    length: int
    batch_first: bool
    selected: Tensor | None = None

    def aligned(self, hidden: Tensor) -> Tensor:
        """Scatter active positions into the exact order used by the projection owner."""
        if hidden.ndim != 2:
            return hidden
        size = self.rows * self.length
        self.VALIDATOR.validate_projection(hidden, size, self.selected)
        if self.selected is not None:
            hidden = hidden.new_zeros((size, hidden.size(-1))).index_copy(
                0, self.selected, hidden
            )
        if self.batch_first:
            return hidden.reshape(self.rows, self.length, hidden.size(-1))
        return hidden.reshape(self.length, self.rows, hidden.size(-1)).transpose(0, 1)

    def flatten(self, mask: Tensor) -> Tensor:
        layout = mask if self.batch_first else mask.transpose(0, 1)
        flat = layout.flatten(0, 1)
        return flat if self.selected is None else flat.index_select(0, self.selected)
