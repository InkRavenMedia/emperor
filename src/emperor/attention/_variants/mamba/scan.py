from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol, cast

import torch
import torch.utils.checkpoint
from torch import Tensor

if TYPE_CHECKING:
    from collections.abc import Callable

    class _CheckpointOps(Protocol):
        def checkpoint(
            self,
            function: Callable[..., tuple[Tensor, Tensor]],
            *inputs: Tensor | None,
            use_reentrant: bool,
            preserve_rng_state: bool,
        ) -> tuple[Tensor, Tensor]: ...


@dataclass(frozen=True, eq=False)
class SelectiveScan:
    """Mamba-1 diagonal recurrence with recomputation inside bounded blocks."""

    signal: Tensor
    steps: Tensor
    transition: Tensor
    drive: Tensor
    readout: Tensor

    def read(
        self, state: Tensor, reset: Tensor | None, chunk_size: int
    ) -> tuple[Tensor, Tensor]:
        length = self.signal.size(1)
        if length == 1:
            return self._block(
                self.signal,
                self.steps,
                self.transition,
                self.drive,
                self.readout,
                state,
                reset,
            )
        if chunk_size >= length:
            chunk_size = (length + 1) // 2
        recompute = torch.is_grad_enabled() and not state.is_meta
        checkpoint_ops = cast("_CheckpointOps", torch.utils.checkpoint)
        reads: list[Tensor] = []
        for start in range(0, length, chunk_size):
            block = slice(start, start + chunk_size)
            inputs = (
                self.signal[:, block],
                self.steps[:, block],
                self.transition,
                self.drive[:, block],
                self.readout[:, block],
                state,
                None if reset is None else reset[:, block],
            )
            if recompute and inputs[0].size(1) > 1:
                # The pure scan block contains no RNG, child calls or mutable cache updates.
                outputs, state = checkpoint_ops.checkpoint(
                    self._block,
                    *inputs,
                    use_reentrant=False,
                    preserve_rng_state=False,
                )
            else:
                outputs, state = self._block(*inputs)
            reads.append(outputs)
        return torch.cat(reads, dim=1), state

    @classmethod
    def _block(
        cls,
        signal: Tensor,
        steps: Tensor,
        transition: Tensor,
        drive: Tensor,
        readout: Tensor,
        state: Tensor,
        reset: Tensor | None,
    ) -> tuple[Tensor, Tensor]:
        retention = (steps.unsqueeze(-1) * transition).exp()
        if reset is not None:
            retention = retention.masked_fill(reset[..., None, None], 0)
        writes = (steps * signal).unsqueeze(-1) * drive.unsqueeze(-2)
        history = cls._prefix(retention, writes, state)
        reads = (history * readout.unsqueeze(-2)).sum(-1)
        # A view of the last row would retain the entire tile for the next chunk.
        return reads, history[:, -1].clone()

    @classmethod
    def _prefix(cls, retention: Tensor, writes: Tensor, initial: Tensor) -> Tensor:
        """Compose adjacent affine updates, then recover the intervening states."""
        length = retention.size(1)
        if length == 1:
            return retention * initial.unsqueeze(1) + writes
        # (a1, b1) after (a0, b0) is (a1*a0, a1*b0+b1).
        second = retention[:, 1::2]
        paired = cls._prefix(
            second * retention[:, 0:-1:2],
            second * writes[:, 0:-1:2] + writes[:, 1::2],
            initial,
        )
        before = torch.cat(
            (initial.unsqueeze(1), paired[:, : (length - 1) // 2]), dim=1
        )
        first = retention[:, ::2] * before + writes[:, ::2]
        result = torch.stack((first[:, : length // 2], paired), dim=2).flatten(1, 2)
        if length % 2:
            result = torch.cat((result, first[:, -1:]), dim=1)
        return result
