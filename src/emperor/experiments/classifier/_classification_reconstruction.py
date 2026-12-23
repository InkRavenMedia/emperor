"""Objectives over the existing mixed image pretraining batches."""

from __future__ import annotations

import re
from copy import deepcopy
from typing import TYPE_CHECKING, Any, Literal, Protocol, cast

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import Tensor

from emperor.datasets.image.classification import (
    MIXED_IMAGE_LABELED_SOURCE_NAMES,
    MixedImagePretrainingExtended,
)
from emperor.experiments._auxiliary_loss import AuxiliaryLoss
from emperor.experiments._cluster import ClusterExperiment
from emperor.experiments._tasks import (
    ExperimentTask,
    ImageClassificationReconstructionObjective,
)

if TYPE_CHECKING:
    from emperor.linears import LinearLayerConfig
    from emperor.patch import PatchConfig

    class _TaskCollectives(Protocol):
        def all_reduce(self, value: Tensor) -> None: ...


_collectives = cast("_TaskCollectives", dist)
_Batch = tuple[Tensor, Tensor, Tensor]
_Stage = Literal["train", "validation", "test"]
_CHECKPOINT_IDENTITY = "emperor_image_classification_reconstruction"
_CHECKPOINT_TRAIN_TOTALS = "image_classification_reconstruction_training_metrics"
_CHECKPOINT_TRAIN_SOURCE_TOTALS = "image_classification_reconstruction_source_metrics"
_POOLED_TOTALS_SHAPE = (2, 4)
_SOURCE_TOTALS_SHAPE = (len(MIXED_IMAGE_LABELED_SOURCE_NAMES), 3)


class _ObservationMask(Protocol):
    def tolist(self) -> list[bool]: ...


class _ImageTaskSettings(Protocol):
    objective: ImageClassificationReconstructionObjective
    class_vocabulary: str
    source_names: tuple[str, ...] | None
    image_height: int
    image_width: int
    mask_ratio: float
    mask_block_size: int
    classifier_head_config: LinearLayerConfig | None
    reconstruction_head_config: LinearLayerConfig | None
    reconstruction_loss_weight: float
    learning_rate: float | None

    @property
    def image_patch(self) -> PatchConfig | None: ...


class _ImageTaskNetwork(Protocol):
    @property
    def cfg(self) -> _ImageTaskSettings: ...

    def spatial_mask(self, images: Tensor, *, deterministic: bool) -> Tensor: ...

    def __call__(
        self, images: Tensor, *, mask: Tensor | None, classify: bool, reconstruct: bool
    ) -> tuple[Tensor | None, Tensor | None, Tensor | None]: ...


class ImageClassificationReconstructionExperiment(ClusterExperiment):
    def __init__(self, network: _ImageTaskNetwork, *, package_key: str) -> None:
        super().__init__(network.cfg)
        self.network = network
        self.cfg = network.cfg
        if self.cfg.source_names is None:
            raise ValueError("The joint image task requires the dataset source names.")
        objective = self.cfg.objective
        self._use_classifier = (
            objective is not ImageClassificationReconstructionObjective.RECONSTRUCTION
        )
        self._use_reconstruction = (
            objective is not ImageClassificationReconstructionObjective.CLASSIFICATION
        )
        self._reconstruction_weight = (
            self.cfg.reconstruction_loss_weight
            if objective is ImageClassificationReconstructionObjective.BOTH
            else 1.0
        )
        self._checkpoint_identity: dict[str, Any] = {
            "version": 2,
            "task": ExperimentTask.IMAGE_CLASSIFICATION_RECONSTRUCTION.command_name,
            "package": package_key,
            "objective": objective.value,
            "class_vocabulary": self.cfg.class_vocabulary,
            "source_names": tuple(self.cfg.source_names),
            "patch_geometry": self._patch_geometry_identity(),
            # The resolved native projection configs include geometry, bank
            # cardinality, and scorer settings. Keep the payload weights-only safe.
            "classifier_head": self._stable_head_repr(
                repr(self.cfg.classifier_head_config)
            ),
            "reconstruction_head": self._stable_head_repr(
                repr(self.cfg.reconstruction_head_config)
            ),
        }
        if self._use_reconstruction:
            self._checkpoint_identity.update(
                mask_ratio=self.cfg.mask_ratio, mask_block_size=self.cfg.mask_block_size
            )
        if objective is ImageClassificationReconstructionObjective.BOTH:
            self._checkpoint_identity["reconstruction_loss_weight"] = (
                self._reconstruction_weight
            )
        if self._local_learning:
            from emperor.neuron import LocalLearningBatch

            encoder = LocalLearningBatch.cluster_for(self.cfg)
            assert encoder is not None
            if objective is not ImageClassificationReconstructionObjective.BOTH:
                raise ValueError(
                    "Local learning requires joint classification and reconstruction."
                )
            self._checkpoint_identity["local_learning"] = encoder.learning_identity()
        self._auxiliary_loss = AuxiliaryLoss("Image classification and reconstruction")
        # Rank-local totals must stay outside DDP's buffer broadcasts.
        self._totals: dict[_Stage, Tensor] = {}
        self._training_interval_loss_totals: Tensor | None = None
        self._training_interval_source_totals: Tensor | None = None
        self._source_totals: dict[_Stage, Tensor] = {}
        self._restored_train_totals: Tensor | None = None
        self._restored_train_source_totals: Tensor | None = None

    @staticmethod
    def _stable_head_repr(representation: str) -> str:
        # Callable-backed activations include a process-local address in their repr.
        return re.sub(r"(<function \S+) at 0x[0-9a-fA-F]+>", r"\1>", representation)

    def _patch_geometry_identity(self) -> dict[str, object]:
        """Bind exact resume to pixel positions even when token and weight shapes agree."""
        patch = self.cfg.image_patch
        if patch is None:
            raise ValueError("The joint image task requires a patch projection.")
        height, width = self.cfg.image_height, self.cfg.image_width
        geometry = patch.geometry()
        return {
            "projection": type(patch).__name__,
            "image_size": (height, width),
            "patch_size": geometry.patch_size,
            "stride": geometry.stride,
            "padding": geometry.padding,
            "grid": geometry.grid(height, width),
            "prefix_tokens": geometry.prefix_tokens,
        }

    def forward(
        self,
        images: Tensor,
        *,
        mask: Tensor | None = None,
        classify: bool = True,
        reconstruct: bool = True,
    ) -> tuple[Tensor | None, Tensor | None, Tensor | None]:
        return self.network(
            images, mask=mask, classify=classify, reconstruct=reconstruct
        )

    @staticmethod
    def _nonempty_inputs(images: Tensor) -> Tensor:
        # A rank with no observations still visits every active parameter.
        return images if images.size(0) else images.new_zeros((1, *images.shape[1:]))

    def _auxiliary_sum(self, value: Tensor | None, images: Tensor) -> Tensor:
        average = self._auxiliary_loss.resolve(value, reference=images).float()
        count = images.size(0)
        return average * count if count else average.reshape(1)[:0].sum()

    def _step(self, batch: _Batch, stage: _Stage) -> Tensor:
        images, source_ids, local_labels = batch
        targets = MixedImagePretrainingExtended.class_targets(source_ids, local_labels)
        if images.size(0) != targets.size(0):
            raise ValueError("Mixed images and labels must share the batch dimension.")
        labeled = targets >= 0
        clean_classification = self._use_classifier and (
            stage != "train" or not self._use_reconstruction
        )
        trainer = self._trainer
        log_training_metrics = (
            stage == "train"
            and trainer is not None
            and bool(trainer.loggers)
            and getattr(trainer, "log_every_n_steps", 0) > 0
        )
        class_loss = reconstruction_loss = auxiliary_sum = images.new_zeros(
            (), dtype=torch.float32
        )
        class_count = masked_count = auxiliary_count = 0
        class_hits = targets.new_zeros(())
        scores = None
        if clean_classification:
            labeled_images = images[labeled]
            logits, _, auxiliary = self(
                self._nonempty_inputs(labeled_images), reconstruct=False
            )
            assert logits is not None
            scores = logits[: labeled_images.size(0)]
            auxiliary_sum = self._auxiliary_sum(auxiliary, labeled_images)
            auxiliary_count = labeled_images.size(0)

        if self._use_reconstruction:
            inputs = self._nonempty_inputs(images)
            mask = self.network.spatial_mask(inputs, deterministic=stage != "train")
            classify = self._use_classifier and not clean_classification
            if self._local_learning and classify:
                classify = bool(labeled.any())
                if self._pending_updates is not None and stage == "train":
                    self._pending_updates.supervised_rows = labeled
            logits, prediction, auxiliary = self(
                inputs,
                mask=mask,
                classify=classify,
            )
            count = images.size(0)
            assert prediction is not None
            errors = (prediction[:count] - images).masked_select(mask[:count]).abs()
            reconstruction_loss = errors.sum(dtype=torch.float32)
            masked_count = errors.numel()
            auxiliary_sum = auxiliary_sum + self._auxiliary_sum(auxiliary, images)
            auxiliary_count += count
            if logits is not None:
                scores = logits[:count][labeled]

        if scores is not None:
            class_labels = targets[labeled]
            class_losses = F.cross_entropy(
                scores.float(), class_labels, reduction="none"
            )
            class_loss = class_losses.sum()
            hits = scores.detach().argmax(1) == class_labels
            class_hits = hits.sum()
            class_count = class_labels.numel()
            # Each source row accumulates count, hits, and cross-entropy sum.
            observations = torch.stack(
                (torch.ones_like(class_labels), hits, class_losses.detach()), dim=1
            )
            source_totals = self._stage_source_totals(stage)
            source_totals.index_add_(
                0, source_ids[labeled], observations.to(source_totals.dtype)
            )
            if log_training_metrics:
                interval_totals = self._training_interval_source_totals
                if interval_totals is None:
                    interval_totals = self._new_totals(_SOURCE_TOTALS_SHAPE)
                    self._training_interval_source_totals = interval_totals
                interval_totals.index_add_(
                    0, source_ids[labeled], observations.to(interval_totals.dtype)
                )

        losses = torch.stack((class_loss, reconstruction_loss, auxiliary_sum))
        counts = targets.new_tensor((class_count, masked_count, auxiliary_count))
        with torch.no_grad():
            # Rows hold sums and denominators. The last column stores class hits.
            totals = self._stage_totals(stage)
            totals[0, :3] += losses.detach()
            totals[1, :3] += counts
            totals[0, 3] += class_hits
            if log_training_metrics:
                interval_losses = self._training_interval_loss_totals
                if interval_losses is None:
                    interval_losses = self._new_totals((2, 2))
                    self._training_interval_loss_totals = interval_losses
                interval_losses[0] += losses[:2].detach()
                interval_losses[1] += counts[:2]
        return self._normalized_loss(losses, counts, distributed=stage == "train")

    def _normalized_loss(
        self, loss_sums: Tensor, counts: Tensor, *, distributed: bool
    ) -> Tensor:
        if distributed and dist.is_initialized():
            _collectives.all_reduce(counts)
            # DDP averages gradients. Recover the gradient of each global mean.
            loss_sums = loss_sums * dist.get_world_size()
        classification, reconstruction, auxiliary = loss_sums / counts.clamp_min(1)
        return classification + self._reconstruction_weight * reconstruction + auxiliary

    def _new_totals(self, shape: tuple[int, int]) -> Tensor:
        dtype = torch.float32 if self.device.type == "mps" else torch.float64
        return torch.zeros(shape, dtype=dtype, device=self.device)

    def _stage_totals(self, stage: _Stage) -> Tensor:
        if stage not in self._totals:
            self._totals[stage] = self._new_totals(_POOLED_TOTALS_SHAPE)
        return self._totals[stage]

    def _stage_source_totals(self, stage: _Stage) -> Tensor:
        if stage not in self._source_totals:
            self._source_totals[stage] = self._new_totals(_SOURCE_TOTALS_SHAPE)
        return self._source_totals[stage]

    def _reset_epoch_totals(self, stage: _Stage) -> None:
        self._totals[stage] = self._new_totals(_POOLED_TOTALS_SHAPE)
        self._source_totals.pop(stage, None)

    @staticmethod
    def _combined_totals(totals: Tensor) -> Tensor:
        combined = totals.clone()
        if dist.is_initialized():
            _collectives.all_reduce(combined)
        return combined

    @staticmethod
    def _observed(counts: Tensor) -> list[bool]:
        return cast(_ObservationMask, counts.gt(0)).tolist()

    def _epoch_metrics(self, stage: _Stage) -> dict[str, Tensor]:
        totals = self._combined_totals(self._stage_totals(stage))
        counts = totals[1, :3]
        losses = totals[0, :3]
        classification, reconstruction, auxiliary = losses / counts.clamp_min(1)
        metrics = {
            f"{stage}/loss": classification
            + self._reconstruction_weight * reconstruction
            + auxiliary,
            f"{stage}/auxiliary_loss": auxiliary,
        }
        has_class_samples, has_masked_values, _ = self._observed(counts)
        if has_class_samples:
            metrics[f"{stage}/class_accuracy"] = totals[0, 3] / counts[0]
            metrics[f"{stage}/class_loss"] = classification
            metrics.update(
                self._source_metrics(stage, self._stage_source_totals(stage))
            )
        if has_masked_values:
            metrics[f"{stage}/reconstruction_loss"] = reconstruction
        return metrics

    def _source_metrics(
        self, prefix: str, totals: Tensor, *, include_example_count: bool = False
    ) -> dict[str, Tensor]:
        totals = self._combined_totals(totals)
        observed = self._observed(totals[:, 0])
        metrics: dict[str, Tensor] = {}
        for source, row, present in zip(
            MIXED_IMAGE_LABELED_SOURCE_NAMES, totals, observed, strict=True
        ):
            if present:
                count, hits, loss = row
                metrics[f"{prefix}/{source}/classification_accuracy"] = hits / count
                metrics[f"{prefix}/{source}/classification_cross_entropy"] = (
                    loss / count
                )
                if include_example_count:
                    metrics[f"{prefix}/{source}/classification_example_count"] = count
        return metrics

    def _training_loss(self, batch: _Batch, batch_idx: int) -> Tensor:
        return self._step(batch, "train")

    def on_before_optimizer_step(self, optimizer: torch.optim.Optimizer) -> None:
        loss_totals = self._training_interval_loss_totals
        step = self.global_step + 1
        interval = getattr(self.trainer, "log_every_n_steps", 0)
        if loss_totals is None or interval <= 0 or step % interval != 0:
            return
        source_totals = self._training_interval_source_totals
        self._training_interval_loss_totals = None
        self._training_interval_source_totals = None
        sums, counts = self._combined_totals(loss_totals)
        class_count, masked_count = counts
        has_class_samples, has_masked_values = self._observed(counts)
        metrics: dict[str, Tensor] = {}
        if has_class_samples:
            metrics["train_step/class_loss"] = sums[0] / class_count
            metrics["train_step/class_example_count"] = class_count
        if has_masked_values:
            metrics["train_step/reconstruction_loss"] = sums[1] / masked_count
            metrics["train_step/reconstruction_masked_value_count"] = masked_count
        if source_totals is not None:
            metrics.update(
                self._source_metrics(
                    "train_step", source_totals, include_example_count=True
                )
            )
        if self.trainer.is_global_zero and metrics:
            # A source missing from this interval must leave a gap in its series.
            # The Lightning step cache would replay its previous observation.
            scalars = {key: value.item() for key, value in metrics.items()}
            for logger in self.loggers:
                logger.log_metrics(scalars, step=step)

    def validation_step(self, batch: _Batch, batch_idx: int) -> Tensor:
        return self._step(batch, "validation")

    def test_step(self, batch: _Batch, batch_idx: int) -> Tensor:
        return self._step(batch, "test")

    def on_train_start(self) -> None:
        super().on_train_start()
        self._training_interval_loss_totals = None
        self._training_interval_source_totals = None
        self._reset_epoch_totals("train")
        # Restore the global sums on one rank to avoid counting them again per rank.
        if self._restored_train_totals is not None and self.trainer.is_global_zero:
            self._stage_totals("train").copy_(self._restored_train_totals)
        if (
            self._restored_train_source_totals is not None
            and self.trainer.is_global_zero
        ):
            self._stage_source_totals("train").copy_(self._restored_train_source_totals)
        self._restored_train_totals = None
        self._restored_train_source_totals = None

    def on_train_epoch_start(self) -> None:
        self._reset_epoch_totals("train")

    def on_validation_epoch_start(self) -> None:
        self._reset_epoch_totals("validation")

    def on_test_epoch_start(self) -> None:
        self._reset_epoch_totals("test")

    def on_train_epoch_end(self) -> None:
        self.log_dict(self._epoch_metrics("train"), batch_size=1)

    def on_validation_epoch_end(self) -> None:
        self.log_dict(self._epoch_metrics("validation"), batch_size=1)

    def on_test_epoch_end(self) -> None:
        self.log_dict(self._epoch_metrics("test"), batch_size=1)

    def configure_optimizers(self):
        if self.cfg.learning_rate is None:
            raise ValueError("The joint image task requires a learning rate.")
        return torch.optim.Adam(self._outer_parameters(), lr=self.cfg.learning_rate)

    def on_save_checkpoint(self, checkpoint: dict[str, Any]) -> None:
        checkpoint[_CHECKPOINT_IDENTITY] = deepcopy(self._checkpoint_identity)
        if "train" in self._totals:
            checkpoint[_CHECKPOINT_TRAIN_TOTALS] = self._combined_totals(
                self._totals["train"]
            ).cpu()
            if self._use_classifier:
                checkpoint[_CHECKPOINT_TRAIN_SOURCE_TOTALS] = self._combined_totals(
                    self._stage_source_totals("train")
                ).cpu()

    def migrate_v1_checkpoint(
        self,
        checkpoint: dict[str, Any],
        *,
        source_patch_geometry: dict[str, object],
    ) -> dict[str, Any]:
        """Upgrade only the identity using geometry recorded by the original run.

        Equal tensor shapes do not establish which pixels were sampled. Require
        independent source metadata here and keep normal checkpoint loading strict.
        The returned mapping shares the original tensors and optimizer state.
        """
        expected = self._checkpoint_identity.copy()
        if expected["version"] != 2:
            raise ValueError("This migration targets only version 2 image identities.")
        geometry = expected.pop("patch_geometry")
        expected["version"] = 1
        if not self._matches_metadata(checkpoint.get(_CHECKPOINT_IDENTITY), expected):
            raise ValueError("Expected a matching version 1 image task identity.")
        if not self._matches_metadata(source_patch_geometry, geometry):
            raise ValueError("Source patch geometry must exactly match the model.")
        return {**checkpoint, _CHECKPOINT_IDENTITY: deepcopy(self._checkpoint_identity)}

    @staticmethod
    def _matches_metadata(recorded: object, expected: dict[str, object]) -> bool:
        # Python treats True, 1 and 1.0 as equal. Identity fields retain their types.
        if not isinstance(recorded, dict) or recorded != expected:
            return False
        fields = cast(dict[str, object], recorded)
        for key, value in expected.items():
            saved = fields[key]
            if type(saved) is not type(value):
                return False
            if isinstance(value, tuple) and any(
                type(item) is not type(reference)
                for item, reference in zip(
                    cast(tuple[object, ...], saved),
                    cast(tuple[object, ...], value),
                    strict=True,
                )
            ):
                return False
        return True

    def on_load_checkpoint(self, checkpoint: dict[str, Any]) -> None:
        identity = checkpoint.get(_CHECKPOINT_IDENTITY)
        if identity != self._checkpoint_identity:
            raise ValueError(
                "Checkpoint must match this image classification and reconstruction "
                "task, package, objective, vocabulary, source tuple and active heads, "
                "including patch geometry, active masking settings and joint loss weight."
            )
        train_totals = checkpoint.get(_CHECKPOINT_TRAIN_TOTALS)
        if train_totals is not None and (
            not isinstance(train_totals, Tensor)
            or train_totals.shape != _POOLED_TOTALS_SHAPE
        ):
            raise ValueError("Checkpoint contains invalid image task metric totals.")
        source_totals = checkpoint.get(_CHECKPOINT_TRAIN_SOURCE_TOTALS)
        if (source_totals is not None) != (
            self._use_classifier and train_totals is not None
        ):
            raise ValueError(
                "Checkpoint must contain matching image task and source metrics "
                "when resuming a classification epoch."
            )
        if source_totals is not None and (
            not isinstance(source_totals, Tensor)
            or source_totals.shape != _SOURCE_TOTALS_SHAPE
        ):
            raise ValueError(
                "Checkpoint contains invalid image task source metric totals."
            )
        self._restored_train_totals = train_totals
        self._restored_train_source_totals = source_totals
