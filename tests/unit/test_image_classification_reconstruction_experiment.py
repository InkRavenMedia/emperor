from types import SimpleNamespace

import pytest
import torch
from torch import Tensor, nn

from emperor.datasets.image.classification import (
    MIXED_IMAGE_CLASS_COUNT,
    MIXED_IMAGE_CLASS_SOURCE_NAMES,
    MIXED_IMAGE_CLASS_VOCABULARY,
)
from emperor.experiments import ImageClassificationReconstructionObjective as Objective
from emperor.experiments.classifier import ImageClassificationReconstructionExperiment


class _Network(nn.Module):
    def __init__(self, objective: Objective = Objective.BOTH) -> None:
        super().__init__()
        self.cfg = SimpleNamespace(
            objective=objective,
            reconstruction_loss_weight=0.25,
            mask_ratio=0.5,
            mask_block_size=4,
            class_vocabulary=MIXED_IMAGE_CLASS_VOCABULARY,
            source_names=MIXED_IMAGE_CLASS_SOURCE_NAMES,
            classifier_head_config=(
                None if objective is Objective.RECONSTRUCTION else (1, 1140, 12)
            ),
            reconstruction_head_config=(
                None if objective is Objective.CLASSIFICATION else (1, 12, 48)
            ),
        )
        self.shared = nn.Parameter(torch.tensor(0.7))
        self.class_gain = nn.Parameter(torch.tensor(1.1))
        self.reconstruction_gain = nn.Parameter(torch.tensor(0.3))
        self.views = []
        self.mask_determinism = []

    def spatial_mask(self, images: Tensor, *, deterministic: bool) -> Tensor:
        self.mask_determinism.append(deterministic)
        mask = torch.zeros_like(images[:, :1], dtype=torch.bool)
        mask[:, :, 0, 0] = True
        mask[:, 0, 1, 1] = images[:, 0, 0, 0] >= 1
        return mask

    def forward(
        self, images: Tensor, *, mask: Tensor | None, classify: bool, reconstruct: bool
    ) -> tuple[Tensor | None, Tensor | None, Tensor]:
        self.views.append((images.size(0), mask is not None, classify, reconstruct))
        inputs = images if mask is None else images.masked_fill(mask, 0)
        encoded = inputs.mean((1, 2, 3)) * self.shared
        scores = None
        if classify:
            logits = encoded[:, None] * self.class_gain
            scores = torch.cat(
                (
                    logits,
                    logits.new_zeros((images.size(0), MIXED_IMAGE_CLASS_COUNT - 1)),
                ),
                dim=1,
            )
        prediction = None
        if reconstruct:
            prediction = (encoded * self.reconstruction_gain)[:, None, None, None]
            prediction = prediction.expand_as(images)
        return scores, prediction, encoded.mean() * 0.1


def _experiment(
    objective: Objective = Objective.BOTH,
) -> ImageClassificationReconstructionExperiment:
    return ImageClassificationReconstructionExperiment(
        _Network(objective), package_key="vit/expert_linear_adaptive"
    )


def _batch() -> tuple[Tensor, Tensor, Tensor]:
    images = torch.tensor([0.5, 1.0, 2.0])[:, None, None, None].expand(3, 3, 2, 2)
    return images, torch.tensor([6, 0, 0]), torch.tensor([-1, 0, 0])


@pytest.mark.parametrize(
    ("objective", "training", "validation", "metric_names"),
    (
        (
            Objective.CLASSIFICATION,
            [(2, False, True, False)],
            [(2, False, True, False)],
            {"class_accuracy", "class_loss"},
        ),
        (
            Objective.RECONSTRUCTION,
            [(3, True, False, True)],
            [(3, True, False, True)],
            {"reconstruction_loss"},
        ),
        (
            Objective.BOTH,
            [(3, True, True, True)],
            [(2, False, True, False), (3, True, False, True)],
            {"class_accuracy", "class_loss", "reconstruction_loss"},
        ),
    ),
)
def test_active_objectives_use_one_training_view_and_report_separate_metrics(
    objective,
    training,
    validation,
    metric_names,
) -> None:
    experiment = _experiment(objective)
    network = experiment.network
    train_loss = experiment.training_step(_batch(), 0)
    train_loss.backward()
    assert network.views == training
    for parameter, active in (
        (network.shared, True),
        (network.class_gain, "class_loss" in metric_names),
        (network.reconstruction_gain, "reconstruction_loss" in metric_names),
    ):
        if active:
            assert parameter.grad.isfinite() and parameter.grad.abs() > 0
        else:
            assert parameter.grad is None
    train_metrics = experiment._epoch_metrics("train")
    torch.testing.assert_close(train_metrics["train/loss"].float(), train_loss)
    if objective is Objective.BOTH:
        assert train_metrics["train/auxiliary_loss"].item() == pytest.approx(0.04375)

    experiment.eval()
    experiment.validation_step(_batch(), 0)
    assert network.views == training + validation
    assert network.mask_determinism == (
        [False, True] if "reconstruction_loss" in metric_names else []
    )
    metrics = experiment._epoch_metrics("validation")
    assert metrics.keys() == {
        f"validation/{key}" for key in metric_names | {"loss", "auxiliary_loss"}
    }
    if "class_accuracy" in metric_names:
        assert metrics["validation/class_accuracy"].item() == 1.0


@pytest.mark.parametrize("real_rows", (0, 1))
@pytest.mark.parametrize("objective", (Objective.CLASSIFICATION, Objective.BOTH))
def test_unlabeled_or_empty_batches_preserve_the_graph(objective, real_rows) -> None:
    experiment = _experiment(objective)
    loss = experiment.training_step(tuple(value[:real_rows] for value in _batch()), 0)
    assert loss.isfinite()
    loss.backward()
    assert experiment.network.class_gain.grad.item() == 0
    assert "train/class_loss" not in experiment._epoch_metrics("train")
    if not real_rows or objective is Objective.CLASSIFICATION:
        assert loss.item() == 0
        assert experiment.network.shared.grad.item() == 0
    if not real_rows and objective is Objective.BOTH:
        assert experiment.network.reconstruction_gain.grad.item() == 0


def test_distributed_terms_match_gradients_of_global_independent_means(
    monkeypatch,
) -> None:
    batch = _batch()
    reference = _experiment()
    reference.training_step(batch, 0).backward()
    local_counts = []

    def include_peer_counts(counts: Tensor) -> None:
        local_counts.append(counts.tolist())
        counts.copy_(counts.new_tensor([2, 15, 3]))

    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 2)
    monkeypatch.setattr(torch.distributed, "all_reduce", include_peer_counts)
    peers = (_experiment(), _experiment())
    for peer, rows in zip(peers, (slice(1), slice(1, None)), strict=True):
        peer.training_step(tuple(value[rows] for value in batch), 0).backward()
    assert local_counts == [[0, 3, 1], [2, 12, 2]]
    for expected, first, second in zip(
        reference.parameters(),
        peers[0].parameters(),
        peers[1].parameters(),
        strict=True,
    ):
        torch.testing.assert_close((first.grad + second.grad) / 2, expected.grad)


def test_task_checkpoint_binds_the_effective_head_settings_and_vocabulary() -> None:
    experiment = _experiment()
    checkpoint = {}
    experiment.on_save_checkpoint(checkpoint)
    _experiment().on_load_checkpoint(checkpoint)
    with pytest.raises(
        ValueError, match="objective, vocabulary, source tuple and active heads"
    ):
        _experiment(Objective.CLASSIFICATION).on_load_checkpoint(checkpoint)
    identity = checkpoint["emperor_image_classification_reconstruction"]
    for field, value in (
        ("class_vocabulary", "mixed-image-classes-v2"),
        ("classifier_head", "different class bank"),
        ("reconstruction_head", "different RGB bank"),
        ("mask_ratio", 0.6),
        ("mask_block_size", 8),
        ("reconstruction_loss_weight", 0.75),
    ):
        incompatible = {
            "emperor_image_classification_reconstruction": {
                **identity,
                field: value,
            }
        }
        with pytest.raises(
            ValueError, match="objective, vocabulary, source tuple and active heads"
        ):
            _experiment().on_load_checkpoint(incompatible)
    with pytest.raises(ValueError, match="must match this image classification"):
        experiment.on_load_checkpoint(
            {"emperor_pretraining_task": "masked-image-pretraining"}
        )


@pytest.mark.parametrize(
    "objective", (Objective.CLASSIFICATION, Objective.RECONSTRUCTION)
)
def test_checkpoint_omits_inactive_masking_or_weight_settings(objective) -> None:
    experiment = _experiment(objective)
    checkpoint = {}
    experiment.on_save_checkpoint(checkpoint)
    identity = checkpoint["emperor_image_classification_reconstruction"]
    assert ("mask_ratio" in identity) is (objective is Objective.RECONSTRUCTION)
    assert ("mask_block_size" in identity) is (objective is Objective.RECONSTRUCTION)
    assert "reconstruction_loss_weight" not in identity


def test_restored_train_totals_continue_only_the_in_progress_epoch() -> None:
    batch = _batch()
    before_pause = _experiment()
    before_pause.training_step(tuple(value[:1] for value in batch), 0)
    checkpoint = {}
    before_pause.on_save_checkpoint(checkpoint)

    resumed = _experiment()
    resumed.on_load_checkpoint(checkpoint)
    resumed.trainer = SimpleNamespace(is_global_zero=True)
    resumed.on_train_start()
    resumed.training_step(tuple(value[1:] for value in batch), 1)

    reference = _experiment()
    reference.training_step(batch, 0)
    torch.testing.assert_close(
        resumed._epoch_metrics("train"), reference._epoch_metrics("train")
    )
    resumed.on_train_epoch_start()
    assert resumed._epoch_metrics("train")["train/loss"].item() == 0
