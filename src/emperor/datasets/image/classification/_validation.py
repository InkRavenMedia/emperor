from __future__ import annotations

from collections.abc import Mapping, Sized
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ._joint import ImageSource

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor

from emperor.datasets._validation import DataModuleValidator

from ._mixed_class_targets import CLASS_COUNTS


class ClassificationSplitValidator(DataModuleValidator):
    @staticmethod
    def validate_padding(padding: int) -> None:
        if padding < 0:
            raise ValueError("Image padding must be nonnegative.")

    @staticmethod
    def validate_view_lengths(training: Sized, validation: Sized) -> None:
        if len(training) != len(validation):
            raise ValueError("Training and validation views must have the same length.")

    @staticmethod
    def validate_stl10_split_size(source: Sized, fit_split: str) -> None:
        if len(source) < 2:
            raise ValueError(f"STL-10 {fit_split} requires at least two images.")


class ImageNet32Validator(DataModuleValidator):
    @staticmethod
    def validate_batch_files(paths: tuple[Path, ...], directory: Path) -> None:
        missing = [path.name for path in paths if not path.is_file()]
        if missing:
            raise FileNotFoundError(
                f"Missing ImageNet-32 files in {directory}: {', '.join(missing)}"
            )

    @staticmethod
    def validate_batch_fields(raw: object, path: Path) -> None:
        if not isinstance(raw, dict) or "data" not in raw or "labels" not in raw:
            raise ValueError(f"{path} must contain ImageNet-32 data and labels.")

    @staticmethod
    def validate_pixel_array(
        pixels: NDArray[np.generic], path: Path, flattened_size: int
    ) -> None:
        if (
            pixels.dtype != np.uint8
            or pixels.ndim != 2
            or pixels.shape[1] != flattened_size
            or len(pixels) == 0
        ):
            raise ValueError(f"{path} must contain an N×3072 uint8 image array.")

    @staticmethod
    def validate_class_labels(
        labels: NDArray[np.generic], image_count: int, path: Path, num_classes: int
    ) -> None:
        if (
            labels.shape != (image_count,)
            or not np.issubdtype(labels.dtype, np.integer)
            or labels.min() < 1
            or labels.max() > num_classes
        ):
            raise ValueError(
                f"{path} must contain one class label in 1…1000 per image."
            )


class MixedTrainLoaderValidator:
    @staticmethod
    def validate_checkpoint_fields(state: dict[str, int]) -> None:
        if state.keys() != {"epoch", "batches_delivered"}:
            raise ValueError(
                "A mixed loader checkpoint requires epoch and batches_delivered."
            )

    @staticmethod
    def validate_checkpoint_progress(epoch: int, delivered: int, loader: Sized) -> None:
        if type(epoch) is not int or epoch < 0:
            raise ValueError("Mixed loader epoch must be a nonnegative integer.")
        if type(delivered) is not int or not 0 <= delivered <= len(loader):
            raise ValueError(
                "Mixed loader batches_delivered exceeds the current schedule."
            )


class JointImageClassificationValidator(DataModuleValidator):
    @staticmethod
    def validate_batch_size(batch_size: int) -> None:
        if batch_size <= 0:
            raise ValueError(
                "Joint image classification requires a positive batch size."
            )

    @staticmethod
    def validate_checkpoint_fields(
        state_dict: Mapping[str, object], fields: frozenset[str]
    ) -> None:
        if not state_dict.keys() <= fields:
            raise ValueError("Unexpected image checkpoint fields.")

    @staticmethod
    def validate_checkpoint_seed(seed: object) -> None:
        if type(seed) is not int or not -(2**63) <= seed < 2**64:
            raise ValueError(
                "An image checkpoint run_seed must be a valid integer seed."
            )


class MixedImageClassificationValidator(JointImageClassificationValidator):
    @staticmethod
    def validate_nonempty_selection(source_names: tuple[str, ...]) -> None:
        if not source_names:
            raise ValueError("Select at least one mixed image source.")

    @staticmethod
    def validate_selected_sources(
        source_names: tuple[str, ...],
        requested: set[str],
        sources: dict[str, type[ImageSource]],
    ) -> None:
        if len(requested) != len(source_names):
            raise ValueError("Mixed image source names must not contain duplicates.")
        unknown = requested.difference(sources)
        if unknown:
            raise ValueError(
                f"Unknown mixed image sources {', '.join(sorted(unknown))}. "
                f"Choose from {', '.join(sources)}."
            )

    @staticmethod
    def validate_checkpoint_sources(
        state_dict: Mapping[str, object], sources: dict[str, type[ImageSource]]
    ) -> None:
        if state_dict:
            if "source_names" not in state_dict:
                raise ValueError("Mixed image checkpoint sources require source_names.")
            saved_sources = state_dict["source_names"]
            active_sources = tuple(sources)
            if saved_sources != active_sources:
                raise ValueError(
                    f"Mixed image checkpoint sources {saved_sources!r} do not match "
                    f"the selected sources {active_sources!r}."
                )

    @staticmethod
    def validate_labeled_sources(
        labeled_only: bool, sources: dict[str, type[ImageSource]]
    ) -> None:
        if labeled_only and sources.keys() == {"stl10"}:
            raise ValueError("A labeled-only image mix requires a labeled source.")

    @staticmethod
    def validate_checkpoint_labeled_only(
        state_dict: Mapping[str, object], labeled_only: bool
    ) -> None:
        if state_dict and state_dict.get("labeled_only", False) is not labeled_only:
            raise ValueError("Mixed image checkpoint labeled-only fit setting differs.")


class MixedImageTargetValidator:
    @staticmethod
    def validate_source_ids(source_ids: Tensor, local_class_ids: Tensor) -> None:
        if (
            source_ids.ndim != 1
            or source_ids.shape != local_class_ids.shape
            or source_ids.device != local_class_ids.device
            or source_ids.dtype != torch.long
            or local_class_ids.dtype != torch.long
        ):
            raise ValueError(
                "Mixed image source and local class IDs must be matching int64 vectors "
                "on the same device."
            )
        if ((source_ids < 0) | (source_ids >= len(CLASS_COUNTS))).any():
            raise ValueError(
                "Mixed image source IDs are outside the canonical source tuple."
            )

    @staticmethod
    def validate_local_class_ids(
        local_class_ids: Tensor, class_counts: Tensor, unlabeled: Tensor
    ) -> None:
        invalid_labels = torch.where(
            unlabeled,
            local_class_ids != -1,
            (local_class_ids < 0) | (local_class_ids >= class_counts),
        )
        if invalid_labels.any():
            raise ValueError(
                "Mixed image local class IDs are invalid for their sources."
            )
