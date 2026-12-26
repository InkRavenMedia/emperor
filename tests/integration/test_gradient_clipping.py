"""One synthetic optimizer update at most, with no external data or checkpoints."""

from datetime import timedelta
from multiprocessing import get_all_start_methods

import pytest
import torch
from lightning import Trainer
from lightning.pytorch.plugins.precision import MixedPrecision, Precision
from lightning.pytorch.strategies import DDPStrategy
from torch import nn
from torch.utils.data import DataLoader

from emperor.experiments.classifier import ClusterExperiment


class _ClipProbe(ClusterExperiment):
    def __init__(self):
        super().__init__(object())
        self.left = nn.Parameter(torch.tensor(0.0))
        self.right = nn.Parameter(torch.tensor(0.0))
        self.before_clip = []

    def configure_optimizers(self):
        return torch.optim.SGD(
            [{"params": [self.left]}, {"params": [self.right]}], lr=0.5
        )

    def _training_loss(self, batch, batch_idx):
        if self.trainer.world_size == 2:
            batch = batch * batch.new_tensor(
                [2, 0] if self.global_rank == 0 else [0, 2]
            )
        return self.left * batch[0] + self.right * batch[1]

    def on_before_optimizer_step(self, optimizer):
        self.before_clip.append(torch.stack([self.left.grad, self.right.grad]))


def _trainer(tmp_path, *, devices=1, **options):
    return Trainer(
        default_root_dir=tmp_path,
        accelerator="cpu",
        devices=devices,
        max_steps=1,
        logger=False,
        enable_checkpointing=False,
        enable_model_summary=False,
        enable_progress_bar=False,
        **options,
    )


@pytest.mark.training
@pytest.mark.parametrize("precision", ["32-true", "bf16-mixed", "scaled", "ddp"])
def test_clip_once_after_accumulation_unscale_and_gradient_sync(tmp_path, precision):
    options = {}
    if precision == "ddp":
        if (
            not torch.distributed.is_available()
            or not torch.distributed.is_gloo_available()
            or "fork" not in get_all_start_methods()
        ):
            pytest.skip("CPU DDP probe requires Gloo and fork")
        options.update(
            devices=2,
            strategy=DDPStrategy(
                process_group_backend="gloo",
                start_method="fork",
                timeout=timedelta(seconds=30),
            ),
        )
    elif precision == "scaled":
        options["plugins"] = MixedPrecision("16-mixed", device="cpu")
    else:
        options["precision"] = precision
    trainer = _trainer(
        tmp_path, gradient_clip_val=0.25, accumulate_grad_batches=2, **options
    )
    model = _ClipProbe()
    gradient = torch.tensor([3e30, -4e30])
    loader = DataLoader([gradient] * 4, batch_size=None)
    trainer.fit(model, train_dataloaders=loader)
    if precision != "ddp":  # forked workers do not return their Python lists
        assert len(model.before_clip) == 1
        torch.testing.assert_close(model.before_clip[0], gradient)
    torch.testing.assert_close(
        torch.stack((model.left, model.right)), torch.tensor([-0.075, 0.1])
    )


@pytest.mark.training
def test_scaler_skips_nonfinite_update_and_backs_off(tmp_path):
    precision = MixedPrecision("16-mixed", device="cpu")
    original_scale = precision.scaler.get_scale()
    trainer = _trainer(tmp_path, gradient_clip_val=1.0, plugins=precision)
    model = _ClipProbe()
    loader = DataLoader([torch.tensor([1e36, 1.0])], batch_size=None)
    trainer.fit(model, train_dataloaders=loader)
    assert torch.isinf(model.before_clip[0][0])
    assert precision.scaler.get_scale() < original_scale
    assert model.left.item() == model.right.item() == 0


class _LateOverflowProbe(_ClipProbe):
    def on_before_optimizer_step(self, optimizer):
        super().on_before_optimizer_step(optimizer)
        self.left.grad.fill_(float("inf"))


@pytest.mark.training
def test_scaler_cannot_skip_overflow_introduced_after_unscaling(tmp_path):
    precision = MixedPrecision("16-mixed", device="cpu")
    trainer = _trainer(tmp_path, gradient_clip_val=1.0, plugins=precision)
    model = _LateOverflowProbe()
    loader = DataLoader([torch.tensor([3.0, 4.0])], batch_size=None)
    with pytest.raises(FloatingPointError, match="non-finite"):
        trainer.fit(model, train_dataloaders=loader)
    assert model.left.item() == model.right.item() == 0


@pytest.mark.parametrize("invalid", [float("nan"), float("inf"), -float("inf")])
def test_nonfinite_gradients_rejected_before_mutating_ordinary_gradients(
    tmp_path, invalid
):
    model = _ClipProbe()
    model.trainer = _trainer(tmp_path, gradient_clip_val=1.0)
    model.left.grad = torch.tensor(invalid)
    model.right.grad = torch.tensor(5.0)
    with pytest.raises(FloatingPointError, match="non-finite"):
        model.configure_gradient_clipping(model.configure_optimizers(), 1.0, "norm")
    assert model.right.grad.item() == 5.0


@pytest.mark.parametrize(
    "limit, algorithm, expected",
    [(0.0, "norm", [3.0, -4.0]), (1.0, "value", [1.0, -1.0])],
)
def test_disabled_and_value_clipping_remain_lightning_owned(
    tmp_path, limit, algorithm, expected
):
    model = _ClipProbe()
    model.trainer = _trainer(
        tmp_path, gradient_clip_val=limit, gradient_clip_algorithm=algorithm
    )
    model.left.grad, model.right.grad = torch.tensor([3.0, -4.0])
    model.configure_gradient_clipping(model.configure_optimizers(), limit, algorithm)
    torch.testing.assert_close(
        torch.stack((model.left.grad, model.right.grad)), torch.tensor(expected)
    )


class _StrategyPrecision(Precision):
    def clip_grad_by_norm(self, optimizer, clip_val):
        self.called_with = (optimizer, clip_val)


def test_strategy_specific_clipping_is_not_replaced(tmp_path):
    plugin = _StrategyPrecision()
    model = _ClipProbe()
    model.trainer = _trainer(tmp_path, gradient_clip_val=1.0, plugins=plugin)
    optimizer = model.configure_optimizers()
    model.left.grad = torch.tensor(5.0)
    model.configure_gradient_clipping(optimizer, 1.0, "norm")
    assert plugin.called_with == (optimizer, 1.0)
    assert model.left.grad.item() == 5.0


def test_mixed_precision_keeps_fused_optimizer_restriction(tmp_path):
    model = _ClipProbe()
    model.trainer = _trainer(tmp_path, gradient_clip_val=1.0, precision="bf16-mixed")
    optimizer = model.configure_optimizers()
    optimizer._step_supports_amp_scaling = True
    with pytest.raises(RuntimeError, match="unscaling"):
        model.configure_gradient_clipping(optimizer, 1.0, "norm")
