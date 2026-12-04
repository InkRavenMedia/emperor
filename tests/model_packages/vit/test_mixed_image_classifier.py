import csv

import pytest
import torch
from lightning import Trainer
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger
from torch import nn
from torch.nn.functional import cross_entropy
from torch.utils.data import DataLoader, TensorDataset

from emperor.datasets.image.classification import MixedImageClassification
from emperor.experiments.classifier import MixedImageClassifier
from tests.support.dataset_metadata import offline_dataset_metadata


class _LogitsEncoder(nn.Module):
    """Make the input logits directly observable, with a differentiable auxiliary loss."""

    def __init__(self):
        super().__init__()
        self.cfg = None
        self.learning_rate = 0.0
        self.bias = nn.Parameter(torch.zeros(105))
        self.auxiliary = nn.Parameter(torch.tensor(0.25))

    def forward(self, logits):
        return logits + self.bias, self.auxiliary


def _predictions(source_predictions, class_predictions):
    logits = torch.zeros(len(source_predictions), 105)
    rows = torch.arange(len(logits))
    logits[rows, source_predictions] = 4
    logits[rows, 5 + torch.tensor(class_predictions)] = 6
    return logits


def test_unmasked_cross_entropies_and_auxiliary_reach_backward():
    model = MixedImageClassifier(_LogitsEncoder())
    logits = _predictions([1, 3], [7, 73])
    sources = torch.tensor([1, 3])
    labels = torch.tensor([7, 73])
    loss = model.training_step((logits, sources, labels), 0)
    expected = cross_entropy(logits[:, :5], sources) + cross_entropy(
        logits[:, 5:], labels
    )
    torch.testing.assert_close(loss, expected + model.encoder.auxiliary)
    loss.backward()
    assert model.encoder.auxiliary.grad.item() == 1
    assert model.encoder.bias.grad[:5].abs().sum() > 0
    assert model.encoder.bias.grad[5:].abs().sum() > 0

    # Fashion-MNIST has no class 73. A larger score for it must still cost loss.
    logits[0, 5 + 73] = 10
    higher_loss = model.training_step((logits, sources, labels), 1)
    assert higher_loss.item() > loss.item()


def test_empty_tail_rank_has_zero_loss_and_no_observations(monkeypatch):
    model = MixedImageClassifier(_LogitsEncoder())
    empty_ids = torch.empty(0, dtype=torch.long)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 2)
    # One example is present on the other rank.
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda count: count.fill_(1))
    loss = model.training_step((torch.empty(0, 105), empty_ids, empty_ids), 0)
    loss.backward()
    assert loss.item() == 0
    assert torch.equal(model.encoder.bias.grad, torch.zeros_like(model.encoder.bias))
    assert model.encoder.auxiliary.grad.item() == 0
    assert model._train_totals.count_nonzero().item() == 0


def test_evaluation_counts_true_sources_and_equal_weight_macro(monkeypatch):
    model = MixedImageClassifier(_LogitsEncoder())
    observed = {}
    monkeypatch.setattr(
        model, "log_dict", lambda values, **kwargs: observed.update(values)
    )
    model.on_validation_epoch_start()
    sources = torch.tensor([0, 0, 1, 2, 3, 4])
    labels = torch.tensor([7, 7, 7, 5, 73, 2])
    logits = _predictions([0, 1, 0, 2, 3, 4], [7, 73, 7, 6, 73, 2])
    model.validation_step((logits[:3], sources[:3], labels[:3]), 0)
    model.validation_step((logits[3:], sources[3:], labels[3:]), 1)
    model.on_validation_epoch_end()
    expected = {
        "mnist": (0.5, 0.5, 0.5),  # Second prediction (Fashion-MNIST, 73) is invalid.
        "fashion-mnist": (0, 1, 0),  # Correct class 7, predicted source MNIST.
        "cifar10": (1, 0, 0),
        "cifar100": (1, 1, 1),
        "svhn": (1, 1, 1),
    }
    for source, accuracies in expected.items():
        for key, value in zip(("dataset", "class", "pair"), accuracies, strict=True):
            assert observed[f"validation/{source}/{key}_accuracy"] == value
    for key, value in {"dataset": 0.7, "class": 0.7, "pair": 0.5}.items():
        assert observed[f"validation/macro_{key}_accuracy"] == pytest.approx(value)
    assert observed["validation/accuracy"] == 0.5
    assert observed["validation/invalid_pair_rate"] == pytest.approx(1 / 6)
    assert observed["validation/class_loss"] == pytest.approx(
        cross_entropy(logits[:, 5:], labels).item()
    )
    assert observed["validation/dataset_loss"] == pytest.approx(
        cross_entropy(logits[:, :5], sources).item()
    )
    expected_mnist_loss = cross_entropy(logits[:2, :5], sources[:2]) + cross_entropy(
        logits[:2, 5:], labels[:2]
    )
    assert observed["validation/mnist/loss"] == pytest.approx(
        expected_mnist_loss.item()
    )


@pytest.mark.training
def test_training_logger_writes_sparse_optimizer_steps_and_final_interval(tmp_path):
    sources = torch.tensor([0, 1, 2, 3, 4, 0, 1, 2] + [0] * 8 + [4] * 4)
    labels = torch.zeros_like(sources)
    logits = _predictions(sources, labels.tolist())
    loader = DataLoader(TensorDataset(logits, sources, labels), batch_size=2)
    trainer = Trainer(
        accelerator="cpu",
        devices=1,
        max_epochs=1,
        accumulate_grad_batches=2,
        logger=CSVLogger(tmp_path, name="mixed"),
        log_every_n_steps=2,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
    )
    trainer.fit(MixedImageClassifier(_LogitsEncoder()), train_dataloaders=loader)
    with (tmp_path / "mixed/version_0/metrics.csv").open() as stream:
        rows = list(csv.DictReader(stream))

    def points(name):
        return [(int(row["step"]), float(row[name])) for row in rows if row.get(name)]

    assert points("train/mnist/pair_accuracy") == [(2, 1), (4, 1)]
    assert points("train/svhn/pair_accuracy") == [(2, 1), (5, 1)]
    for metric in ("dataset_accuracy", "class_accuracy", "pair_accuracy"):
        assert points(f"train/macro_{metric}") == [(2, 1)]
    assert trainer.callback_metrics["train/macro_pair_accuracy"].item() == 1


@pytest.mark.training
def test_mid_epoch_best_checkpoint_resumes_exact_train_metrics(tmp_path):
    class ImageLogitsEncoder(_LogitsEncoder):
        def forward(self, images):
            pixel = images[:, 0, 16, 16, None]
            return super().forward(pixel * torch.linspace(0, 1, 105))

    def fit(name, resume_path=None):
        logger = CSVLogger(tmp_path, name=name)
        encoder = ImageLogitsEncoder()
        encoder.learning_rate = 1e-6
        best = ModelCheckpoint(
            dirpath=tmp_path / name / "checkpoints",
            monitor="validation/accuracy",
            mode="max",
            save_last=True,
            save_on_train_epoch_end=False,
        )
        trainer = Trainer(
            accelerator="cpu",
            devices=1,
            max_epochs=1,
            limit_train_batches=8,
            val_check_interval=0.5,
            log_every_n_steps=3,
            callbacks=[best],
            logger=logger,
            num_sanity_val_steps=0,
            enable_progress_bar=False,
            enable_model_summary=False,
        )
        with offline_dataset_metadata(
            MixedImageClassification, tmp_path, seed=13
        ) as data:
            trainer.fit(
                MixedImageClassifier(encoder),
                datamodule=data,
                ckpt_path=resume_path,
            )
        with (tmp_path / name / "version_0" / "metrics.csv").open() as stream:
            intervals = {
                int(row["step"]): {
                    k: float(v) for k, v in row.items() if k.startswith("train/") and v
                }
                for row in csv.DictReader(stream)
                if row.get("train/loss")
            }
        epoch_metrics = {
            k: v.item()
            for k, v in trainer.callback_metrics.items()
            if k.startswith("train/")
        }
        return best.best_model_path, intervals, epoch_metrics, encoder.bias.detach()

    best, original, original_epoch, original_bias = fit("original")
    saved = torch.load(best, weights_only=True)
    assert saved["global_step"] == 4
    counts = saved["mixed_image_training_metrics"]
    assert counts["epoch"][:, 0].sum() == 6
    assert counts["interval"][:, 0].sum() == 2
    _, resumed, resumed_epoch, resumed_bias = fit("resumed", best)
    assert resumed.keys() == {6, 8}
    for step, metrics in resumed.items():
        assert metrics == pytest.approx(original[step])
    assert resumed_epoch == pytest.approx(original_epoch)
    assert torch.count_nonzero(original_bias)
    torch.testing.assert_close(original_bias, resumed_bias, rtol=0, atol=0)
