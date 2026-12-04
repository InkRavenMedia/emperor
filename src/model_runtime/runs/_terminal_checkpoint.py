from __future__ import annotations

from pathlib import Path
from typing import cast

from lightning import LightningModule, Trainer
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint

from emperor.experiments.classifier import MixedImageClassifier


class _CheckpointWriter(ModelCheckpoint):
    """Typed access to Lightning's pinned checkpoint-writing operation."""

    @staticmethod
    def save(callback: ModelCheckpoint, trainer: Trainer, target: str) -> None:
        cast(_CheckpointWriter, callback)._save_checkpoint(trainer, target)


class TrainEndModelCheckpoint(ModelCheckpoint):
    """Write the final optimizer and model state in the process that owns the fit."""

    def on_train_end(self, trainer: Trainer, pl_module: LightningModule) -> None:
        super().on_train_end(trainer, pl_module)
        save_terminal_last_checkpoint(trainer, self)


class MixedMacroCheckpoint(TrainEndModelCheckpoint):
    """Keep the latest state even when validation covered only some sources."""

    def on_validation_end(self, trainer: Trainer, pl_module: LightningModule) -> None:
        if (
            isinstance(pl_module, MixedImageClassifier)
            and pl_module.validation_has_partial_coverage
        ):
            if not self._should_skip_saving_checkpoint(trainer):
                self._save_last_checkpoint(trainer, self._monitor_candidates(trainer))
            return
        super().on_validation_end(trainer, pl_module)


class MixedMacroEarlyStopping(EarlyStopping):
    def on_validation_end(self, trainer: Trainer, pl_module: LightningModule) -> None:
        if (
            isinstance(pl_module, MixedImageClassifier)
            and pl_module.validation_has_partial_coverage
        ):
            return
        super().on_validation_end(trainer, pl_module)


def save_terminal_last_checkpoint(
    trainer: Trainer,
    checkpoint_callback: ModelCheckpoint | None,
) -> str | None:
    """Force one full-state, exact-path last checkpoint after successful fit."""

    if checkpoint_callback is None:
        return None
    if checkpoint_callback.save_last is not True:
        raise RuntimeError(
            "Terminal checkpoint saving requires ModelCheckpoint.save_last=True."
        )
    if checkpoint_callback.save_weights_only:
        raise RuntimeError(
            "Terminal checkpoint saving requires a full-state ModelCheckpoint."
        )
    if checkpoint_callback.dirpath is None:
        raise RuntimeError(
            "Terminal checkpoint saving requires Lightning to resolve the "
            "ModelCheckpoint directory."
        )

    target = checkpoint_callback.format_checkpoint_name(
        {},
        checkpoint_callback.CHECKPOINT_NAME_LAST,
    )
    expected_target = Path(checkpoint_callback.dirpath) / "last.ckpt"
    if Path(target) != expected_target:
        raise RuntimeError(
            "Terminal checkpoint naming must resolve to the exact configured "
            "path 'checkpoints/last.ckpt'."
        )

    checkpoint_callback.last_model_path = target
    _CheckpointWriter.save(checkpoint_callback, trainer, target)
    return target


__all__ = ["save_terminal_last_checkpoint"]
