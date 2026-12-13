from abc import abstractmethod
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from importlib import import_module
from typing import Protocol

import numpy as np
from numpy.typing import NDArray
from torch import Tensor


class _Visible(Protocol):
    @abstractmethod
    def set_visible(self, visible: bool) -> None:
        """Show or hide an axis."""


class _ImageAxes(_Visible, Protocol):
    @abstractmethod
    def imshow(self, image: NDArray[np.generic]) -> object:
        """Draw the array on these axes."""

    @abstractmethod
    def get_xaxis(self) -> _Visible:
        """Return the horizontal axis."""

    @abstractmethod
    def get_yaxis(self) -> _Visible:
        """Return the vertical axis."""

    @abstractmethod
    def set_title(self, title: str) -> object:
        """Label this subplot."""


@dataclass(frozen=True)
class ImageGrid:
    rows: int
    columns: int
    scale: float = 1.5

    @staticmethod
    def display_images(images: Tensor) -> Tensor:
        """Convert channel-first batches to grayscale planes or channel-last images."""
        if images.size(1) == 1:
            return images[:, 0]
        return images.permute(0, 2, 3, 1)

    def show(
        self,
        imgs: Iterable[Tensor | NDArray[np.generic]],
        titles: Sequence[str] | None = None,
    ) -> NDArray[np.object_]:
        plt = import_module("matplotlib.pyplot")

        figsize = (self.columns * self.scale, self.rows * self.scale)
        _, grid = plt.subplots(self.rows, self.columns, figsize=figsize, squeeze=False)
        axes: NDArray[np.object_] = grid.flatten()
        rendered_count = 0
        ax: _ImageAxes
        for i, (ax, image) in enumerate(zip(axes, imgs, strict=False)):
            rendered_count = i + 1
            pixels = (
                image.detach().cpu().numpy() if isinstance(image, Tensor) else image
            )
            ax.imshow(pixels)
            ax.get_xaxis().set_visible(False)
            ax.get_yaxis().set_visible(False)
            if titles:
                ax.set_title(titles[i])
        for ax in axes[rendered_count:]:
            ax.set_visible(False)
        return axes
