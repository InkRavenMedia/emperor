from __future__ import annotations

from typing import TYPE_CHECKING, cast

from torch import Tensor

from emperor.experiments._config_validation import ExperimentConfigValidator

if TYPE_CHECKING:
    from emperor.experiments._cluster import ClusterExperiment


class ClusterExperimentValidator(ExperimentConfigValidator):
    @staticmethod
    def validate_local_training_settings(model: ClusterExperiment) -> None:
        if (
            model.trainer.world_size != 1
            or model.trainer.accumulate_grad_batches != 1
            or model.trainer.precision not in ("32-true", 32, "32")
            or not model.automatic_optimization
        ):
            raise ValueError(
                "Local learning requires one FP32 device, automatic optimization "
                "and one batch per optimizer step."
            )

    @staticmethod
    def validate_local_training_batch(batch: object) -> None:
        if isinstance(batch, (list, tuple)):
            if not batch:
                raise ValueError("Local learning requires a nonempty training batch.")
            inputs = cast(list[object] | tuple[object, ...], batch)[0]
        else:
            inputs = getattr(batch, "images", batch)
        if isinstance(inputs, Tensor) and not inputs.size(0):
            raise ValueError("Local learning requires a nonempty training batch.")


class ExperimentLossValidator:
    @staticmethod
    def validate_auxiliary_loss(value: object, owner: str) -> None:
        if not isinstance(value, Tensor) or value.numel() != 1:
            raise ValueError(f"{owner} auxiliary loss must be a scalar tensor.")

    @staticmethod
    def validate_perplexity_token_loss(token_loss: object) -> None:
        if (
            not isinstance(token_loss, Tensor)
            or token_loss.numel() != 1
            or not token_loss.is_floating_point()
        ):
            raise ValueError(
                "Perplexity token loss must be a scalar floating-point tensor."
            )
