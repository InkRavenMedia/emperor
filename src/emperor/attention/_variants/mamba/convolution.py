import torch
from torch import Tensor, nn
from torch.nn import functional as F


class CausalConvolution(nn.Module):
    """Past-only depthwise taps and a history of the last K-1 valid inputs."""

    def __init__(self, width: int, kernel_size: int) -> None:
        super().__init__()
        bound = kernel_size**-0.5
        self.weight = nn.Parameter(
            torch.empty(width, kernel_size).uniform_(-bound, bound)
        )
        self.bias = nn.Parameter(torch.empty(width).uniform_(-bound, bound))

    def forward(
        self,
        signal: Tensor,
        history: Tensor,
        excluded: Tensor | None,
        reset: Tensor | None,
    ) -> tuple[Tensor, Tensor]:
        channels = signal.transpose(1, 2)
        weight = self.weight.to(signal.dtype)
        bias = self.bias.to(signal.dtype)
        if signal.size(1) == 1:
            if reset is not None:
                history = history.masked_fill(reset.unsqueeze(1), 0)
            window = torch.cat((history, channels), dim=-1)
            result = (window * weight).sum(-1) + bias
            if excluded is None:
                return result.unsqueeze(1), window[..., 1:].clone()
            retained = torch.where(excluded.unsqueeze(1), history, window[..., 1:])
            return result.unsqueeze(1), retained

        order = None
        counts = None
        if excluded is not None:
            # Compact valid inputs, assigning skipped rows distinct slots in the
            # unused tail. No data-dependent allocation or host-side count.
            positions = torch.arange(signal.size(1), device=signal.device)
            counts = (~excluded).cumsum(-1)
            slots = torch.where(
                excluded, signal.size(1) - 1 - positions + counts, counts - 1
            )
            order = slots.unsqueeze(1).expand_as(channels)
            channels = torch.empty_like(channels).scatter_(2, order, channels)
        source = torch.cat((history, channels), dim=-1)
        if counts is None:
            tail = source[..., signal.size(1) :].clone()
        else:
            last = counts[:, -1:] + torch.arange(history.size(-1), device=signal.device)
            tail = source.gather(-1, last.unsqueeze(1).expand_as(history))
        if reset is None:
            result = F.conv1d(source, weight.unsqueeze(1), bias, groups=signal.size(-1))
        else:
            # A reset only removes taps preceding its own physical position.
            positions = torch.arange(signal.size(1), device=signal.device)
            starts = positions if counts is None else F.pad(counts[:, :-1], (1, 0))
            boundaries = (
                (starts + history.size(-1)).masked_fill(~reset, 0).cummax(-1).values
            )
            start = signal.size(1) if counts is None else counts[:, -1:]
            last = start + torch.arange(history.size(-1), device=signal.device)
            tail = tail.masked_fill((last < boundaries[:, -1:]).unsqueeze(1), 0)
            if order is not None:
                boundaries = torch.empty_like(boundaries).scatter_(
                    1, order[:, 0], boundaries
                )
            taps = positions[:, None] + torch.arange(
                weight.size(-1), device=signal.device
            )
            windows = source.unfold(-1, weight.size(-1), 1)
            clean = windows.masked_fill(taps < boundaries[:, None, :, None], 0)
            result = torch.einsum("bhtk,hk->bht", clean, weight) + bias[:, None]
        if order is not None:
            result = result.gather(2, order)
        return result.transpose(1, 2), tail
