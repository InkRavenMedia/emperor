from dataclasses import dataclass
from typing import cast

from emperor.patch._validation import PatchGeometryValidator


@dataclass(frozen=True, slots=True)
class PatchGeometry:
    VALIDATOR = PatchGeometryValidator

    patch_size: int
    stride: int
    padding: int
    prefix_tokens: int
    _minimum_extent: int

    @classmethod
    def from_windows(
        cls,
        kernel_size: int | None,
        stride: int | None,
        padding: int | None,
        class_token_flag: bool | None,
        *,
        depth: int = 1,
    ) -> "PatchGeometry":
        cls.VALIDATOR.validate_window_parameters(
            kernel_size, stride, padding, class_token_flag
        )

        kernel_size = cast(int, kernel_size)
        padding = cast(int, padding)
        stride = cast(int, stride)
        field = 1
        step = 1
        border = 0
        minimum_extent = 1
        for _ in range(depth):
            field += (kernel_size - 1) * step
            border += padding * step
            step *= stride
            minimum_extent = max(minimum_extent, field - 2 * border)
        return cls(
            field, step, border, int(class_token_flag is not False), minimum_extent
        )

    def grid(self, height: int, width: int) -> tuple[int, int]:
        self.VALIDATOR.validate_spatial_extent(self._minimum_extent, height, width)
        rows = (height + 2 * self.padding - self.patch_size) // self.stride + 1
        columns = (width + 2 * self.padding - self.patch_size) // self.stride + 1
        return rows, columns

    def patch_count(self, height: int, width: int) -> int:
        rows, columns = self.grid(height, width)
        return rows * columns

    def sequence_length(self, height: int, width: int) -> int:
        return self.patch_count(height, width) + self.prefix_tokens

    def validate_coverage(self, height: int, width: int) -> None:
        self.VALIDATOR.validate_coverage(
            self, height, width, self._uncovered_pixels(height, width)
        )

    def _uncovered_pixels(self, height: int, width: int) -> int:
        rows, columns = self.grid(height, width)
        covered_height = self._covered_extent(height, rows)
        covered_width = self._covered_extent(width, columns)
        return height * width - covered_height * covered_width

    def _covered_extent(self, size: int, windows: int) -> int:
        covered = 0
        previous_end = 0
        for index in range(windows):
            start = index * self.stride - self.padding
            end = min(start + self.patch_size, size)
            covered += max(0, end - max(start, previous_end))
            previous_end = max(previous_end, end)
        return covered
