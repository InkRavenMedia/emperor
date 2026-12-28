from __future__ import annotations

import math
from itertools import accumulate
from typing import TYPE_CHECKING, cast

import torch
from torch import Tensor

from emperor.compression._methods import SuperTokenConfig
from emperor.compression._projection import RowProjection
from emperor.compression._slots import SlotCompression
from emperor.compression._variants.spatial_validation import SuperTokenValidator

if TYPE_CHECKING:
    from emperor.compression._config import CompressionConfig
    from emperor.layers import LayerState


class _PatchGrid:
    """Partition a rectangular grid into exactly the requested number of cells."""

    def __init__(self, rows: int, columns: int, budget: int) -> None:
        self.rows = rows
        self.columns = columns
        self.size = min(budget, rows * columns)
        # Approximate square cells. Bound the number of row bands so every
        # band and every cell within it can receive at least one patch.
        bands = round(math.sqrt(self.size * rows / columns))
        bands = min(rows, self.size, max(bands, math.ceil(self.size / columns)))
        width, extra = divmod(self.size, bands)
        self.widths = [width + (band < extra) for band in range(bands)]
        self.offsets = list(accumulate(self.widths, initial=0))

    def pack_indices(self) -> tuple[Tensor, Tensor, Tensor]:
        cells: list[list[int]] = [[] for _ in range(self.size)]
        for row in range(self.rows):
            band = row * len(self.widths) // self.rows
            for column in range(self.columns):
                position = column * self.widths[band] // self.columns
                cells[self.offsets[band] + position].append(row * self.columns + column)

        capacity = max(map(len, cells))
        original_order = [0] * (self.rows * self.columns)
        for index, cell in enumerate(cells):
            for offset, patch in enumerate(cell):
                original_order[patch] = index * capacity + offset
            cell.extend([-1] * (capacity - len(cell)))
        indices = torch.tensor(cells, dtype=torch.long)
        return (
            indices.clamp_min(0),
            (indices >= 0).unsqueeze(-1),
            torch.tensor(original_order),
        )

    def neighborhoods(self, neighbors: int) -> Tensor:
        count = min(neighbors, self.size)
        bands = len(self.widths)
        height = min(
            bands, max(math.ceil(math.sqrt(count)), math.ceil(count / min(self.widths)))
        )
        width = math.ceil(count / height)
        neighborhoods: list[list[int]] = []
        for band, columns in enumerate(self.widths):
            for column in range(columns):
                x = (column + 0.5) / columns
                distances: list[tuple[float, int]] = []
                for row in self.__window(band, bands, height):
                    row_width = self.widths[row]
                    center = int(x * row_width)
                    for position in self.__window(center, row_width, width):
                        dx = (x - (position + 0.5) / row_width) * self.columns
                        dy = (band - row) * self.rows / bands
                        distances.append(
                            (dx * dx + dy * dy, self.offsets[row] + position)
                        )
                neighborhoods.append([index for _, index in sorted(distances)[:count]])
        return torch.tensor(neighborhoods, dtype=torch.long)

    @staticmethod
    def __window(center: int, size: int, span: int) -> range:
        start = max(0, min(center - span // 2, size - span))
        return range(start, min(start + span, size))


class SuperTokenCompression(SlotCompression):
    """Refine local patch associations, then reuse them for redistribution."""

    METHOD_CONFIG = SuperTokenConfig
    VALIDATOR = SuperTokenValidator

    patch_indices: Tensor
    valid_patches: Tensor
    original_order: Tensor
    neighborhoods: Tensor

    def __init__(
        self, config: CompressionConfig, overrides: CompressionConfig | None = None
    ) -> None:
        super().__init__(config, overrides)
        settings = self.cfg.method_or_default(SuperTokenConfig)
        layout = self.cfg.patch_layout
        assert layout is not None
        grid = _PatchGrid(
            cast(int, layout.rows), cast(int, layout.columns), self.slot_budget
        )
        indices, valid, order = grid.pack_indices()
        self.register_buffer("patch_indices", indices, persistent=False)
        self.register_buffer("valid_patches", valid, persistent=False)
        self.register_buffer("original_order", order, persistent=False)
        self.register_buffer(
            "neighborhoods",
            grid.neighborhoods(settings.neighbors or 9),
            persistent=False,
        )
        self.refinement_iterations = settings.refinement_iterations or 1
        self.temperature = settings.temperature or 1.0
        self.similarity_model = (
            RowProjection(
                settings.similarity_model_config, self.feature_width, self.feature_width
            )
            if settings.similarity_model_config is not None
            else None
        )

    def _pool(
        self, tokens: Tensor, state_type: type[LayerState], batch_size: int
    ) -> tuple[Tensor, Tensor | None, Tensor | None]:
        descriptors, loss = (
            self.similarity_model(tokens, state_type, batch_size=batch_size)
            if self.similarity_model is not None
            else (None, None)
        )
        features = tokens if descriptors is None else descriptors
        scale = math.sqrt(self.feature_width) * self._temperature(
            self.temperature, features
        )
        with torch.autocast(device_type=tokens.device.type, enabled=False):
            dtype = torch.promote_types(tokens.dtype, torch.float32)
            values = tokens.to(dtype)[:, self.patch_indices]
            keys = (
                values
                if descriptors is None
                else self._similarity_keys(descriptors, dtype)[:, self.patch_indices]
            )
            initial = self.__cell_means(values)
            centers = initial if descriptors is None else self.__cell_means(keys)
            for _ in range(self.refinement_iterations - 1):
                weights = self.__associate(keys, centers, scale)
                centers = self.__aggregate(keys, weights, centers)
            weights = self.__associate(keys, centers, scale)
            pooled = self.__aggregate(values, weights, initial)
        return (
            pooled.to(tokens.dtype),
            loss,
            weights if self.use_native_decoder else None,
        )

    def __cell_means(self, patches: Tensor) -> Tensor:
        valid = patches.masked_fill(~self.valid_patches, 0)
        return valid.sum(dim=2) / self.valid_patches.sum(dim=1)

    def __associate(self, keys: Tensor, centers: Tensor, scale: float) -> Tensor:
        # Gather K candidates once per cell, shared across its patches.
        candidates = centers[:, self.neighborhoods]
        scores = keys @ candidates.transpose(-1, -2)
        limit = torch.finfo(scores.dtype).max / 4
        weights = (scores / scale).clamp(-limit, limit).softmax(dim=-1)
        return weights.masked_fill(~self.valid_patches, 0)

    def __aggregate(self, patches: Tensor, weights: Tensor, fallback: Tensor) -> Tensor:
        contributions = weights.transpose(-1, -2) @ patches
        masses = weights.sum(dim=2)
        destinations = self.neighborhoods.flatten()
        sums = torch.zeros_like(fallback).index_add_(
            1, destinations, contributions.flatten(1, 2)
        )
        mass = (
            masses.new_zeros(fallback.shape[:2])
            .index_add_(1, destinations, masses.flatten(1, 2))
            .unsqueeze(-1)
        )
        epsilon = torch.finfo(mass.dtype).eps
        return torch.where(mass > epsilon, sums / mass.clamp_min(epsilon), fallback)

    def _expand(
        self,
        slots: Tensor,
        context: object,
        state_type: type[LayerState],
        batch_size: int,
    ) -> tuple[Tensor, None]:
        weights = cast(Tensor, context)
        with torch.autocast(device_type=slots.device.type, enabled=False):
            patches = weights @ slots.to(weights.dtype)[:, self.neighborhoods]
            restored = patches.flatten(1, 2).index_select(1, self.original_order)
        return restored.to(slots.dtype), None
