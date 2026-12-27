import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import create_autospec

import pytest
import torch
import torch.nn.functional as F
from lightning import Trainer
from torch import Tensor, nn

from emperor.datasets.image.classification import (
    MIXED_IMAGE_CLASS_COUNT,
    MIXED_IMAGE_CLASS_SOURCE_NAMES,
    MIXED_IMAGE_CLASS_VOCABULARY,
)
from emperor.experiments import ExperimentTask
from emperor.experiments import ImageClassificationReconstructionObjective as Objective
from emperor.experiments.classifier import ImageClassificationReconstructionExperiment
from emperor.linears import LinearLayerConfig
from emperor.patch import LinearPatchEmbeddingConfig
from models.catalog import model_package
from models.vit.expert_linear_adaptive.experiment_config import (
    ExperimentConfig,
    ImageClassificationReconstructionModelConfig,
)


class _Head(LinearLayerConfig):
    def __init__(self, output_dim: int, bank_size: int, *, sigmoid: bool = False):
        super().__init__(input_dim=1, output_dim=output_dim)
        self.bank_size = bank_size
        self.sigmoid = sigmoid

    def __repr__(self) -> str:
        settings = (self.input_dim, self.output_dim, self.bank_size)
        return repr((*settings, F.sigmoid) if self.sigmoid else settings)


class _Network(nn.Module):
    def __init__(self, objective: Objective = Objective.BOTH) -> None:
        super().__init__()
        self.cfg = ImageClassificationReconstructionModelConfig(
            image_height=2,
            image_width=2,
            experiment_config=ExperimentConfig(
                patch_config=LinearPatchEmbeddingConfig(
                    patch_size=1, stride=1, padding=0
                )
            ),
            objective=objective,
            reconstruction_loss_weight=0.25,
            mask_ratio=0.5,
            mask_block_size=4,
            class_vocabulary=MIXED_IMAGE_CLASS_VOCABULARY,
            source_names=MIXED_IMAGE_CLASS_SOURCE_NAMES,
            classifier_head_config=(
                None if objective is Objective.RECONSTRUCTION else _Head(1140, 12)
            ),
            reconstruction_head_config=(
                None if objective is Objective.CLASSIFICATION else _Head(12, 48)
            ),
        )
        self.shared = nn.Parameter(torch.tensor(0.7))
        self.class_gain = nn.Parameter(torch.tensor(1.1))
        self.reconstruction_gain = nn.Parameter(torch.tensor(0.3))
        self.views: list[tuple[int, bool, bool, bool]] = []
        self.mask_determinism: list[bool] = []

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


def _experiment_with_activation_heads() -> ImageClassificationReconstructionExperiment:
    network = _Network()
    network.cfg.classifier_head_config = _Head(1140, 12, sigmoid=True)
    network.cfg.reconstruction_head_config = _Head(12, 48, sigmoid=True)
    return ImageClassificationReconstructionExperiment(
        network, package_key="vit/expert_linear_adaptive"
    )


def _batch() -> tuple[Tensor, Tensor, Tensor]:
    images = torch.tensor([0.5, 1.0, 2.0])[:, None, None, None].expand(3, 3, 2, 2)
    return images, torch.tensor([6, 0, 0]), torch.tensor([-1, 0, 0])


def _batch_by_source() -> tuple[Tensor, Tensor, Tensor]:
    images = torch.tensor([0.5, 1.0, 2.0, 0.25, 3.0])[:, None, None, None]
    return (
        images.expand(5, 3, 2, 2),
        torch.tensor([6, 0, 0, 0, 2]),
        torch.tensor([-1, 0, 1, 0, 3]),
    )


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
    assert isinstance(network, _Network)
    train_loss = experiment.training_step(_batch(), 0)
    train_loss.backward()
    assert network.views == training
    for parameter, active in (
        (network.shared, True),
        (network.class_gain, "class_loss" in metric_names),
        (network.reconstruction_gain, "reconstruction_loss" in metric_names),
    ):
        if active:
            assert parameter.grad is not None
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
    expected_keys = {
        f"validation/{key}" for key in metric_names | {"loss", "auxiliary_loss"}
    }
    if "class_accuracy" in metric_names:
        expected_keys.update(
            (
                "validation/mnist/classification_accuracy",
                "validation/mnist/classification_cross_entropy",
            )
        )
        assert metrics["validation/class_accuracy"].item() == 1.0
    assert metrics.keys() == expected_keys


@pytest.mark.parametrize("stage", ("train", "validation", "test"))
@pytest.mark.parametrize("objective", (Objective.CLASSIFICATION, Objective.BOTH))
def test_source_metrics_use_the_observed_labels_and_per_source_means(stage, objective):
    experiment = _experiment(objective)
    batch = _batch_by_source()
    step = (
        experiment.training_step
        if stage == "train"
        else getattr(experiment, f"{stage}_step")
    )
    step(batch, 0)
    metrics = experiment._epoch_metrics(stage)

    images = batch[0][1:]
    network = experiment.network
    assert isinstance(network, _Network)
    if stage == "train" and objective is Objective.BOTH:
        images = images.masked_fill(network.spatial_mask(images, deterministic=True), 0)
    expected_logits = torch.zeros((4, MIXED_IMAGE_CLASS_COUNT))
    expected_logits[:, 0] = images.mean((1, 2, 3)) * network.shared * network.class_gain
    expected_losses = F.cross_entropy(
        expected_logits, torch.tensor([0, 1, 0, 23]), reduction="none"
    )
    torch.testing.assert_close(
        metrics[f"{stage}/class_loss"].float(), expected_losses.mean()
    )
    torch.testing.assert_close(
        metrics[f"{stage}/mnist/classification_cross_entropy"].float(),
        expected_losses[:3].mean(),
    )
    torch.testing.assert_close(
        metrics[f"{stage}/cifar10/classification_cross_entropy"].float(),
        expected_losses[3],
    )
    assert metrics[f"{stage}/class_accuracy"].item() == 0.5
    assert metrics[f"{stage}/mnist/classification_accuracy"].item() == 2 / 3
    assert metrics[f"{stage}/cifar10/classification_accuracy"].item() == 0.0
    assert {name.split("/")[1] for name in metrics if name.count("/") == 2} == {
        "mnist",
        "cifar10",
    }


@pytest.mark.parametrize("real_rows", (0, 1))
@pytest.mark.parametrize("objective", (Objective.CLASSIFICATION, Objective.BOTH))
def test_unlabeled_or_empty_batches_preserve_the_graph(objective, real_rows) -> None:
    experiment = _experiment(objective)
    loss = experiment.training_step(tuple(value[:real_rows] for value in _batch()), 0)
    assert loss.isfinite()
    loss.backward()
    assert isinstance(experiment.network, _Network)
    assert experiment.network.class_gain.grad is not None
    assert experiment.network.class_gain.grad.item() == 0
    assert "train/class_loss" not in experiment._epoch_metrics("train")
    if not real_rows or objective is Objective.CLASSIFICATION:
        assert loss.item() == 0
        assert experiment.network.shared.grad is not None
        assert experiment.network.shared.grad.item() == 0
    if not real_rows and objective is Objective.BOTH:
        assert experiment.network.reconstruction_gain.grad is not None
        assert experiment.network.reconstruction_gain.grad.item() == 0


def test_training_logs_objective_losses_and_sparse_source_metrics() -> None:
    experiment = _experiment()
    logged = []
    logger = SimpleNamespace(
        log_metrics=lambda metrics, *, step: logged.append((metrics, step))
    )
    experiment.trainer = SimpleNamespace(
        global_step=6366, loggers=[logger], log_every_n_steps=2, is_global_zero=True
    )
    batch = _batch_by_source()
    selections = (slice(None, 2), slice(2, 4), slice(4, None), slice(4, None))
    for index, selection in enumerate(selections):
        experiment.training_step(tuple(value[selection] for value in batch), index)
        experiment.on_before_optimizer_step(None)
        experiment.trainer.global_step += 1
        assert len(logged) == (index + 1) // 2

    for index, ((metrics, step), source, class_count, masked_count) in enumerate(
        zip(logged, ("mnist", "cifar10"), (3, 2), (18, 12), strict=True)
    ):
        assert step == 6368 + index * 2
        reference = _experiment()
        for batch_index, selection in enumerate(selections[2 * index : 2 * index + 2]):
            reference.training_step(
                tuple(value[selection] for value in batch), batch_index
            )
        epoch_metrics = reference._epoch_metrics("train")
        prefix = f"train_step/{source}/classification_"
        assert set(metrics) == {
            prefix + "accuracy",
            prefix + "cross_entropy",
            prefix + "example_count",
            "train_step/class_loss",
            "train_step/class_example_count",
            "train_step/reconstruction_loss",
            "train_step/reconstruction_masked_value_count",
        }
        assert metrics[prefix + "example_count"] == class_count
        assert metrics["train_step/class_example_count"] == class_count
        assert metrics["train_step/reconstruction_masked_value_count"] == masked_count
        for key in (
            prefix + "accuracy",
            prefix + "cross_entropy",
            "train_step/class_loss",
            "train_step/reconstruction_loss",
        ):
            assert metrics[key] == pytest.approx(
                float(epoch_metrics[key.replace("train_step/", "train/", 1)])
            )
    assert experiment._source_totals["train"][:, 0].sum() == 5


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


def test_distributed_source_metrics_reduce_counts_hits_and_loss_sums(monkeypatch):
    batch = _batch_by_source()
    reference = _experiment()
    reference.validation_step(batch, 0)
    expected = reference._epoch_metrics("validation")
    left, right = _experiment(), _experiment()
    left.validation_step(tuple(value[:3] for value in batch), 0)
    right.validation_step(tuple(value[3:] for value in batch), 0)
    peer_totals = iter(
        (right._totals["validation"], right._source_totals["validation"])
    )

    def include_peer_totals(totals: Tensor) -> None:
        totals.add_(next(peer_totals))

    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "all_reduce", include_peer_totals)
    torch.testing.assert_close(left._epoch_metrics("validation"), expected)


def test_task_checkpoint_restores_head_configs_across_processes(tmp_path: Path) -> None:
    experiment = _experiment_with_activation_heads()
    checkpoint: dict[str, dict[str, object]] = {}
    experiment.on_save_checkpoint(checkpoint)
    saved = tmp_path / "heads.ckpt"
    torch.save(checkpoint, saved)
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import runpy, sys, torch\n"
            "factory = runpy.run_path(sys.argv[1])['_experiment_with_activation_heads']\n"
            "factory().on_load_checkpoint(torch.load(sys.argv[2], weights_only=True))\n",
            __file__,
            str(saved),
        ],
        check=True,
    )

    identity_key = "emperor_image_classification_reconstruction"
    identity = checkpoint[identity_key]
    legacy = {
        **identity,
        "classifier_head": "(1, 1140, 12, <function sigmoid at 0x1234>)",
        "reconstruction_head": "(1, 12, 48, <function sigmoid at 0x1234>)",
    }
    original = legacy.copy()
    with pytest.raises(ValueError, match="must match this image classification"):
        experiment.on_load_checkpoint({identity_key: legacy})
    assert legacy == original
    for field in ("classifier_head", "reconstruction_head"):
        head = identity[field]
        assert isinstance(head, str)
        assert head.endswith("<function sigmoid>)")
        mismatch = {**identity, field: head.replace("sigmoid", "tanh")}
        with pytest.raises(ValueError, match="must match this image classification"):
            experiment.on_load_checkpoint({identity_key: mismatch})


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
        ("version", 1),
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


def _assert_restored_metrics(
    resumed: ImageClassificationReconstructionExperiment,
    reference: ImageClassificationReconstructionExperiment,
) -> None:
    torch.testing.assert_close(
        resumed._epoch_metrics("train"), reference._epoch_metrics("train")
    )


def test_restored_train_totals_continue_only_the_in_progress_epoch() -> None:
    batch = _batch_by_source()
    before_pause = _experiment()
    before_pause.training_step(tuple(value[:3] for value in batch), 0)
    checkpoint = {}
    before_pause.on_save_checkpoint(checkpoint)
    source_key = "image_classification_reconstruction_source_metrics"

    resumed = _experiment()
    resumed.on_load_checkpoint(checkpoint)
    resumed.trainer = SimpleNamespace(is_global_zero=True, loggers=[])
    resumed.on_train_start()
    resumed.training_step(tuple(value[3:] for value in batch), 1)

    reference = _experiment()
    reference.training_step(batch, 0)
    _assert_restored_metrics(resumed, reference)
    resumed_checkpoint = {}
    resumed.on_save_checkpoint(resumed_checkpoint)
    assert source_key in resumed_checkpoint

    resumed.on_train_epoch_start()
    assert resumed._epoch_metrics("train")["train/loss"].item() == 0
    resumed.training_step(batch, 0)
    _assert_restored_metrics(resumed, reference)


@pytest.mark.parametrize("embedding", ["LINEAR", "CNN"])
def test_exact_resume_binds_geometry_even_with_equal_token_counts(
    embedding: str, tmp_path: Path
) -> None:
    package = model_package("vit/expert_linear_adaptive")
    assert package is not None

    def build(stride: int) -> ImageClassificationReconstructionExperiment:
        options = package.runtime_defaults_spec.parse_overrides(
            dict(
                cluster_flag=False,
                hidden_dim=8,
                stack_num_layers=1,
                objective="classification",
                image_patch_size=8,
                image_patch_stride=stride,
                image_patch_embedding=embedding,
            )
        )
        config = package.build_configuration(
            experiment_task=ExperimentTask.IMAGE_CLASSIFICATION_RECONSTRUCTION,
            config_overrides=options,
        )
        assert config.sequence_length == 17
        model = package.build_model(config)
        assert isinstance(model, ImageClassificationReconstructionExperiment)
        return model.cpu().eval()

    original = build(8)
    checkpoint: dict[str, dict[str, object]] = {}
    original.on_save_checkpoint(checkpoint)
    identity_key = "emperor_image_classification_reconstruction"
    expected_geometry = {
        "projection": "LinearPatchEmbeddingConfig"
        if embedding == "LINEAR"
        else "ConvPatchEmbeddingConfig",
        "image_size": (32, 32),
        "patch_size": 8,
        "stride": 8,
        "padding": 0,
        "grid": (4, 4),
        "prefix_tokens": 1,
    }
    assert checkpoint[identity_key]["version"] == 2
    assert checkpoint[identity_key]["patch_geometry"] == expected_geometry
    path = tmp_path / "geometry.ckpt"
    torch.save({**checkpoint, "state_dict": original.state_dict()}, path)
    saved = torch.load(path, weights_only=True)
    restored = build(8)
    restored.on_load_checkpoint(saved)
    restored.load_state_dict(saved["state_dict"], strict=True)
    images = torch.linspace(0, 1, 3 * 32 * 32).reshape(1, 3, 32, 32)
    with torch.no_grad():
        torch.testing.assert_close(
            restored(images)[0], original(images)[0], rtol=0, atol=0
        )
    other_grid = build(7)
    other_checkpoint: dict[str, dict[str, object]] = {}
    other_grid.on_save_checkpoint(other_checkpoint)
    assert other_checkpoint[identity_key]["patch_geometry"] == {
        **expected_geometry,
        "stride": 7,
    }
    other_grid.load_state_dict(saved["state_dict"], strict=True)
    with pytest.raises(ValueError, match="patch geometry"):
        other_grid.on_load_checkpoint(saved)


def test_v1_migration_requires_matching_source_geometry_and_preserves_state() -> None:
    experiment = _experiment()
    experiment.training_step(_batch_by_source(), 0)
    key = "emperor_image_classification_reconstruction"
    saved = {"state_dict": experiment.state_dict(), "global_step": 141555}
    experiment.on_save_checkpoint(saved)
    original_identity = saved[key]
    legacy = dict(original_identity, version=1)
    geometry = legacy.pop("patch_geometry")
    source = {**saved, key: legacy}

    with pytest.raises(ValueError, match="patch geometry"):
        experiment.on_load_checkpoint(source)
    migrated = experiment.migrate_v1_checkpoint(source, source_patch_geometry=geometry)
    assert migrated[key] == original_identity
    assert source[key] is legacy and legacy["version"] == 1
    assert "patch_geometry" not in legacy
    for field in source.keys() - {key}:
        assert migrated[field] is source[field]
    restored = _experiment()
    restored.on_load_checkpoint(migrated)
    restored.load_state_dict(migrated["state_dict"], strict=True)
    for invalid in (
        {},
        dict(geometry, stride=2),
        dict(geometry, image_size=(2, 3)),
        dict(geometry, image_size=(2.0, 2)),
        dict(geometry, prefix_tokens=True),
        dict(geometry, projection="ConvPatchEmbeddingConfig"),
    ):
        with pytest.raises(ValueError, match="patch geometry"):
            experiment.migrate_v1_checkpoint(source, source_patch_geometry=invalid)
    for identity in (
        original_identity,
        dict(legacy, version=True),
        dict(legacy, patch_geometry=geometry),
        dict(legacy, package="other"),
        dict(legacy, classifier_head=None),
        dict(legacy, mask_ratio=0.1),
        dict(legacy, reconstruction_loss_weight=0.75),
    ):
        with pytest.raises(ValueError, match="version 1"):
            experiment.migrate_v1_checkpoint(
                {**source, key: identity}, source_patch_geometry=geometry
            )


def test_incomplete_resume_cannot_replace_valid_restored_totals() -> None:
    original = _experiment()
    original.training_step(_batch_by_source(), 0)
    saved: dict[str, dict[str, object] | Tensor] = {}
    original.on_save_checkpoint(saved)
    restored = _experiment()
    restored.on_load_checkpoint(saved)
    identity_key = "emperor_image_classification_reconstruction"
    totals_key = "image_classification_reconstruction_training_metrics"
    source_key = "image_classification_reconstruction_source_metrics"
    for missing in (source_key, totals_key, identity_key):
        incomplete = {key: value for key, value in saved.items() if key != missing}
        with pytest.raises(ValueError):
            restored.on_load_checkpoint(incomplete)
    saved_identity = saved[identity_key]
    assert isinstance(saved_identity, dict)
    identity = saved_identity.copy()
    identity.pop("patch_geometry")
    with pytest.raises(ValueError, match="patch geometry"):
        restored.on_load_checkpoint({identity_key: identity})
    restored.trainer = create_autospec(
        Trainer, instance=True, is_global_zero=True, loggers=[]
    )
    restored.on_train_start()
    _assert_restored_metrics(restored, original)


def test_checkpoint_validator_runs_before_either_total_is_replaced(monkeypatch) -> None:
    model = _experiment()
    model.training_step(_batch_by_source(), 0)
    saved = {}
    model.on_save_checkpoint(saved)
    restored = _experiment()
    restored.on_load_checkpoint(saved)
    pooled = restored._restored_train_totals
    sources = restored._restored_train_source_totals
    assert pooled is not None and sources is not None

    class RejectSourceTotals(ImageClassificationReconstructionExperiment.VALIDATOR):
        @staticmethod
        def validate_source_totals(
            source_totals, train_totals, use_classifier, shape
        ) -> None:
            raise ValueError("rejected source totals")

    monkeypatch.setattr(restored, "VALIDATOR", RejectSourceTotals)
    with pytest.raises(ValueError, match="rejected source totals"):
        restored.on_load_checkpoint(
            {
                key: value.clone() if isinstance(value, Tensor) else value
                for key, value in saved.items()
            }
        )
    assert restored._restored_train_totals is pooled
    assert restored._restored_train_source_totals is sources
