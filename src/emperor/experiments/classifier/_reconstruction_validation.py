from __future__ import annotations

from typing import TYPE_CHECKING, cast

from torch import Tensor

from emperor.experiments._tasks import ImageClassificationReconstructionObjective
from emperor.experiments._validation import ClusterExperimentValidator

if TYPE_CHECKING:
    from emperor.patch import PatchConfig


class ImageClassificationReconstructionValidator(ClusterExperimentValidator):
    @staticmethod
    def validate_source_names(source_names: tuple[str, ...] | None) -> None:
        if source_names is None:
            raise ValueError("The joint image task requires the dataset source names.")

    @staticmethod
    def validate_local_learning_objective(
        objective: ImageClassificationReconstructionObjective,
    ) -> None:
        if objective is not ImageClassificationReconstructionObjective.BOTH:
            raise ValueError(
                "Local learning requires joint classification and reconstruction."
            )

    @staticmethod
    def validate_patch_projection(patch: PatchConfig | None) -> None:
        if patch is None:
            raise ValueError("The joint image task requires a patch projection.")

    @staticmethod
    def validate_image_batch_size(images: Tensor, targets: Tensor) -> None:
        if images.size(0) != targets.size(0):
            raise ValueError("Mixed images and labels must share the batch dimension.")

    @staticmethod
    def validate_optimizer_learning_rate(learning_rate: float | None) -> None:
        if learning_rate is None:
            raise ValueError("The joint image task requires a learning rate.")

    @staticmethod
    def validate_migration_version(version: object) -> None:
        if version != 2:
            raise ValueError("This migration targets only version 2 image identities.")

    @classmethod
    def validate_migration_source(
        cls,
        identity: object,
        expected: dict[str, object],
        source_patch_geometry: dict[str, object],
        geometry: dict[str, object],
    ) -> None:
        cls.validate_exact_metadata(
            identity, expected, "Expected a matching version 1 image task identity."
        )
        cls.validate_exact_metadata(
            source_patch_geometry,
            geometry,
            "Source patch geometry must exactly match the model.",
        )

    @staticmethod
    def validate_exact_metadata(
        recorded: object, expected: dict[str, object], error_message: str
    ) -> None:
        if not isinstance(recorded, dict) or recorded != expected:
            raise ValueError(error_message)
        fields = cast(dict[str, object], recorded)
        for key, value in expected.items():
            saved = fields[key]
            if type(saved) is not type(value):
                raise ValueError(error_message)
            if isinstance(value, tuple) and any(
                type(item) is not type(reference)
                for item, reference in zip(
                    cast(tuple[object, ...], saved),
                    cast(tuple[object, ...], value),
                    strict=True,
                )
            ):
                raise ValueError(error_message)

    @staticmethod
    def validate_checkpoint_identity(
        identity: object, expected: dict[str, object]
    ) -> None:
        if identity != expected:
            raise ValueError(
                "Checkpoint must match this image classification and reconstruction "
                "task, package, objective, vocabulary, source tuple and active heads, "
                "including patch geometry, active masking settings and joint loss weight."
            )

    @staticmethod
    def validate_train_totals(train_totals: object, shape: tuple[int, int]) -> None:
        if train_totals is not None and (
            not isinstance(train_totals, Tensor) or train_totals.shape != shape
        ):
            raise ValueError("Checkpoint contains invalid image task metric totals.")

    @staticmethod
    def validate_source_totals(
        source_totals: object,
        train_totals: object,
        use_classifier: bool,
        shape: tuple[int, int],
    ) -> None:
        if (source_totals is not None) != (use_classifier and train_totals is not None):
            raise ValueError(
                "Checkpoint must contain matching image task and source metrics "
                "when resuming a classification epoch."
            )
        if source_totals is not None and (
            not isinstance(source_totals, Tensor) or source_totals.shape != shape
        ):
            raise ValueError(
                "Checkpoint contains invalid image task source metric totals."
            )
