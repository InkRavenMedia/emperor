from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from torch import Tensor, nn

    from ..reference import ExitIdentity, ReferenceRun


class ExitIdentityValidator:
    @staticmethod
    def validate_reference_identity(identity: ExitIdentity) -> None:
        if (
            not all(
                type(s) is str and s.strip()
                for s in (identity.checkpoint, identity.preprocessing)
            )
            or type(identity.cap) is not int
            or identity.cap < 1
        ):
            raise ValueError(
                "A checkpoint, preprocessing identity and positive cap are required."
            )
        if (
            type(identity.classes) is not tuple
            or len(identity.classes) < 2
            or not all(type(name) is str and name.strip() for name in identity.classes)
            or len(set(identity.classes)) != len(identity.classes)
        ):
            raise ValueError("Expected distinct ordered classes.")

    @staticmethod
    def validate_evaluation_model(model: nn.Module, classes: tuple[str, ...]) -> None:
        if any(module.training for module in model.modules()):
            raise ValueError("Reference inference requires evaluation mode.")
        width = getattr(
            model,
            "num_classes",
            getattr(getattr(model, "cfg", None), "output_dim", None),
        )
        if width is not None and width != len(classes):
            raise ValueError("Class count differs from the model output width.")

    @staticmethod
    def validate_ids(ids: tuple[str, ...]) -> None:
        if (
            not ids
            or type(ids) is not tuple
            or len(set(ids)) != len(ids)
            or not all(type(item) is str and item.strip() for item in ids)
        ):
            raise ValueError("Expected unique nonempty sample identifiers.")

    @staticmethod
    def validate_labeled_samples(
        identity: ExitIdentity, ids: tuple[str, ...], logits: Tensor, labels: Tensor
    ) -> None:
        if (
            logits.shape != (len(ids), identity.cap, len(identity.classes))
            or labels.shape != (len(ids),)
            or labels.dtype != torch.long
            or labels.device != logits.device
        ):
            raise ValueError(
                "Expected aligned [sample, depth, class] logits and one label per sample."
            )
        if (labels < 0).any() or (labels >= len(identity.classes)).any():
            raise ValueError("Labels must index the declared classes.")


class ReferenceRunValidator:
    @staticmethod
    def validate_entry(
        run: ReferenceRun, owner: nn.Module, hidden: Tensor, cap: int
    ) -> None:
        if (
            id(owner) not in run.owner_ids
            or run.entered
            or hidden.size(0) != run.size
            or cap != run.identity.cap
        ):
            raise ValueError("Incompatible reference model, batch or depth schedule.")


class ExitReferenceValidator:
    @staticmethod
    def validate_query_identity(
        identity: ExitIdentity,
        reference: ExitIdentity,
        query_ids: tuple[str, ...],
        reference_ids: tuple[str, ...],
    ) -> None:
        if identity != reference:
            raise ValueError("Incompatible or stale exit reference.")
        identity.validate_ids(query_ids)
        if not set(query_ids).isdisjoint(reference_ids):
            raise ValueError("Query and reference samples must be disjoint.")

    @staticmethod
    def validate_exclusive_binding(current: ReferenceRun | None) -> None:
        if current is not None:
            raise ValueError("Nested exit references are unsupported.")

    @staticmethod
    def validate_checkpoint_identity(
        identity: ExitIdentity, captured: ExitIdentity
    ) -> None:
        if identity != captured:
            raise ValueError("Incompatible or stale model checkpoint.")

    @staticmethod
    def validate_complete_trajectory(run: ReferenceRun) -> None:
        if not run.entered or not run.depths.all():
            raise ValueError(
                "Incomplete trajectory or escape before the selected exit."
            )
