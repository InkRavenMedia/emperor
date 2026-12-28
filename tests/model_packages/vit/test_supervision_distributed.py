"""Compare DDP gradients and denominators with the actual joint task on one process."""

from datetime import timedelta

import pytest
import torch
from torch import distributed as dist
from torch import nn
from torch.nn.parallel import DistributedDataParallel

from emperor.supervision import (
    ClassificationConsistencySupervisionConfig,
    EmbeddingReconstructionSupervisionConfig,
    PredictorConfig,
    PredictorOptions,
    TargetOptions,
)
from tests.model_packages.vit.test_supervision import joint_model


def fixed_mask(images, *, deterministic):
    mask = images.new_zeros((len(images), 1, *images.shape[2:]), dtype=torch.bool)
    mask[:, :, ::2] = True
    return mask


class JointLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.task = joint_model(
            ClassificationConsistencySupervisionConfig(target=TargetOptions.LABELS),
            EmbeddingReconstructionSupervisionConfig(
                predictor_config=PredictorConfig(option=PredictorOptions.LINEAR)
            ),
        )
        self.task.network.spatial_mask = fixed_mask
        for module in self.task.modules():
            if isinstance(module, nn.Dropout):
                module.p = 0.0

    def forward(self, batch):
        return self.task.training_step(batch, 0)


def compare_partitions(rank, init):
    torch.set_num_threads(1)
    torch.manual_seed(717)
    model = JointLoss()
    batch = (
        torch.randn(3, 3, 32, 32),
        torch.tensor([0, 5, 6]),
        torch.tensor([1, 999, -1]),
    )
    full = model(batch)
    full.backward()
    expected = {
        name: p.grad.clone()
        for name, p in model.named_parameters()
        if p.grad is not None
    }
    assert any(
        "supervision.objectives" in name and grad.abs().sum() > 0
        for name, grad in expected.items()
    )
    dist.init_process_group(
        "gloo", init_method=init, rank=rank, world_size=2, timeout=timedelta(seconds=40)
    )
    try:
        distributed = DistributedDataParallel(model)
        for boundary in (2, 3):
            # Rank one receives only unlabeled data, then no data.
            local = tuple(x[:boundary] if rank == 0 else x[boundary:] for x in batch)
            distributed.zero_grad(set_to_none=True)
            loss = distributed(local)
            loss.backward()
            average = loss.detach().clone()
            dist.all_reduce(average)
            torch.testing.assert_close(average / 2, full.detach())
            for name, p in model.named_parameters():
                if name in expected:
                    torch.testing.assert_close(
                        p.grad,
                        expected[name],
                        rtol=2e-4,
                        atol=2e-6,
                        msg=lambda detail,
                        key=name,
                        split=boundary: f"{key} with partition {split}. {detail}",
                    )
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(
    not dist.is_available() or not dist.is_gloo_available(),
    reason="CPU Gloo backend unavailable",
)
@pytest.mark.training
def test_gloo_uneven_supervision_gradients_match_one_combined_batch(tmp_path):
    torch.multiprocessing.spawn(
        compare_partitions,
        args=((tmp_path / "ddp-init").as_uri(),),
        nprocs=2,
        join=True,
    )
