"""Spatial dimensions shared by image projection, token sizing and pixel decoding."""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class PatchGeometry:
    """Effective square windows in input pixels, independent of the batch size."""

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
        if type(kernel_size) is not int or kernel_size <= 0:
            raise ValueError("patch_size must be a positive integer.")
        if type(stride) is not int or stride <= 0:
            raise ValueError("stride must be a positive integer.")
        if type(padding) is not int or padding < 0:
            raise ValueError("padding must be a nonnegative integer.")
        if class_token_flag is not None and type(class_token_flag) is not bool:
            raise TypeError("class_token_flag must be bool or None.")

        field = 1
        step = 1
        border = 0
        minimum_extent = 1
        for _ in range(depth):
            field += (kernel_size - 1) * step
            border += padding * step
            step *= stride
            # Every intermediate feature map needs at least one window per axis.
            minimum_extent = max(minimum_extent, field - 2 * border)
        return cls(
            field, step, border, int(class_token_flag is not False), minimum_extent
        )

    def grid(self, height: int, width: int) -> tuple[int, int]:
        if height < self._minimum_extent or width < self._minimum_extent:
            raise ValueError(
                f"Patch projection requires spatial height and width of at least "
                f"{self._minimum_extent} pixels, received {height}x{width}."
            )
        rows = (height + 2 * self.padding - self.patch_size) // self.stride + 1
        columns = (width + 2 * self.padding - self.patch_size) // self.stride + 1
        return rows, columns

    def patch_count(self, height: int, width: int) -> int:
        rows, columns = self.grid(height, width)
        return rows * columns

    def sequence_length(self, height: int, width: int) -> int:
        return self.patch_count(height, width) + self.prefix_tokens

    def validate_coverage(self, height: int, width: int) -> None:
        """A decoder must predict every source pixel, including both trailing edges."""
        rows, columns = self.grid(height, width)
        covered_height = self._covered_extent(height, rows)
        covered_width = self._covered_extent(width, columns)
        uncovered = height * width - covered_height * covered_width
        if uncovered:
            raise ValueError(
                f"Image patch geometry leaves {uncovered} pixels uncovered for "
                f"reconstruction of {height}x{width} with patch_size={self.patch_size}, "
                f"stride={self.stride}, padding={self.padding}."
            )

    def _covered_extent(self, size: int, windows: int) -> int:
        """Count the union of clipped intervals without double-counting overlap."""
        covered = 0
        previous_end = 0
        for index in range(windows):
            start = index * self.stride - self.padding
            end = min(start + self.patch_size, size)
            covered += max(0, end - max(start, previous_end))
            previous_end = max(previous_end, end)
        return covered
