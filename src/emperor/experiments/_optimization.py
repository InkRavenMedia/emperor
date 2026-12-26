from __future__ import annotations

from lightning import LightningModule
from lightning.pytorch.plugins.precision import MixedPrecision, Precision
from torch.optim import Optimizer

from emperor.nn import GradientNorm


class ExperimentModule(LightningModule):
    """Clip unscaled, synchronized gradients at Lightning's optimizer boundary."""

    def configure_gradient_clipping(
        self,
        optimizer: Optimizer,
        gradient_clip_val: int | float | None = None,
        gradient_clip_algorithm: str | None = None,
    ) -> None:
        if self.fabric is not None:
            return super().configure_gradient_clipping(
                optimizer, gradient_clip_val, gradient_clip_algorithm
            )
        trainer = self.trainer
        plugin = trainer.precision_plugin
        limit = (
            trainer.gradient_clip_val
            if gradient_clip_val is None
            else gradient_clip_val
        )
        algorithm = gradient_clip_algorithm or trainer.gradient_clip_algorithm or "norm"
        # Preserve custom and sharded clipping, fused-optimizer checks and
        # Lightning's validation of conflicting Trainer and hook settings.
        if (
            limit is None
            or limit <= 0
            or algorithm != "norm"
            or trainer.gradient_clip_val not in (None, limit)
            or trainer.gradient_clip_algorithm not in (None, algorithm)
            or type(plugin).clip_grad_by_norm is not Precision.clip_grad_by_norm
            or type(plugin).clip_gradients
            not in (Precision.clip_gradients, MixedPrecision.clip_gradients)
            or (
                isinstance(plugin, MixedPrecision)
                and getattr(optimizer, "_step_supports_amp_scaling", False)
            )
        ):
            return super().configure_gradient_clipping(
                optimizer, gradient_clip_val, gradient_clip_algorithm
            )

        try:
            GradientNorm.clip(plugin.main_params(optimizer), limit)
        except FloatingPointError:
            if not self._scaler_will_skip(plugin, optimizer):
                raise

    @staticmethod
    def _scaler_will_skip(plugin: Precision, optimizer: Optimizer) -> bool:
        # A callback may introduce overflow *after* unscale. Only defer to
        # GradScaler if it actually recorded overflow for this optimizer.
        if not isinstance(plugin, MixedPrecision):
            return False
        scaler = plugin.scaler
        if scaler is None or not scaler.is_enabled():
            return False
        # PyTorch has no public per-optimizer overflow query. Fail closed if
        # this read-only query is unavailable, rather than apply a bad step.
        found_inf = getattr(scaler, "_found_inf_per_device", None)
        return found_inf is not None and any(found_inf(optimizer).values())
