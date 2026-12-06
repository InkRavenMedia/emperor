from dataclasses import replace

import pytest
import torch

from emperor.datasets.image.classification import Cifar10
from models.catalog import model_package
from models.vit.expert_linear_adaptive_cluster.experiment_config import (
    MaskedImageModelConfig,
)
from models.vit.expert_linear_adaptive_cluster.masked_image import MaskedImagePretrainer


@pytest.fixture
def pretrainer(request):
    package = model_package("vit/expert_linear_adaptive_cluster")
    values = package.runtime_defaults_spec.parse_overrides(
        {
            "image_patch_size": 5,
            "image_patch_stride": 3,
            "image_patch_embedding": getattr(request, "param", "LINEAR"),
            "stack_num_layers": 1,
            "cluster_x_axis_total_neurons": 1,
        }
    )
    backbone = package.build_configuration(dataset=Cifar10, config_overrides=values)
    config = MaskedImageModelConfig.from_backbone(backbone, 0.5, 4)
    return MaskedImagePretrainer(config).eval()


def test_masks_hide_half_the_blocks_and_replay_per_held_out_image(pretrainer):
    images = torch.randn(4, 3, 32, 32)
    training = pretrainer.spatial_mask(images, deterministic=False)
    assert not torch.equal(
        training, pretrainer.spatial_mask(images, deterministic=False)
    )
    rng_state = torch.get_rng_state()
    fixed = pretrainer.spatial_mask(images, deterministic=True)
    assert torch.equal(torch.get_rng_state(), rng_state)
    assert torch.equal(
        fixed[[3, 1]], pretrainer.spatial_mask(images[[3, 1]], deterministic=True)
    )
    assert torch.equal(
        fixed[2:3], pretrainer.spatial_mask(images[2:3], deterministic=True)
    )
    for mask in (training, fixed):
        assert mask.shape == (4, 1, 32, 32)
        assert mask.flatten(1).sum(dim=1).tolist() == [512] * 4
        blocks = mask[:, :, ::4, ::4]
        assert torch.equal(mask, blocks.repeat_interleave(4, 2).repeat_interleave(4, 3))


def test_overlapping_patches_cannot_observe_hidden_target_pixels(pretrainer):
    images = torch.randn(2, 3, 32, 32)
    mask = pretrainer.spatial_mask(images, deterministic=True)
    received = []
    pretrainer.encoder.patch.register_forward_pre_hook(
        lambda module, args: received.append(args[0])
    )
    with torch.no_grad():
        original, _ = pretrainer.reconstruct(images, mask)
        changed, _ = pretrainer.reconstruct(images.masked_fill(mask, 10.0), mask)
    torch.testing.assert_close(original, changed)
    torch.testing.assert_close(received[0], images.masked_fill(mask, 0))
    assert torch.equal(received[0], received[1])


@pytest.mark.parametrize("pretrainer", ["LINEAR", "CNN"], indirect=True)
def test_patch_decoder_averages_overlap_including_the_four_corners(pretrainer):
    captured = []
    pretrainer.decoder.register_forward_hook(
        lambda module, args, out: captured.append(out)
    )
    images = torch.randn(1, 3, 32, 32)
    mask = pretrainer.spatial_mask(images, deterministic=True)
    with torch.no_grad():
        reconstructed, _ = pretrainer.reconstruct(images, mask)
    (patches,) = captured
    assert patches.shape == (1, 100, 75)
    patches = patches.reshape(10, 10, 3, 5, 5)
    # Pixel (3, 3) receives votes from four overlapping patches.
    expected = torch.stack(
        (
            patches[0, 0, :, 3, 3],
            patches[0, 1, :, 3, 0],
            patches[1, 0, :, 0, 3],
            patches[1, 1, :, 0, 0],
        )
    ).mean(0)
    torch.testing.assert_close(reconstructed[0, :, 3, 3], expected)
    for y, row, dy in ((0, 0, 0), (31, 9, 4)):
        for x, col, dx in ((0, 0, 0), (31, 9, 4)):
            torch.testing.assert_close(
                reconstructed[0, :, y, x], patches[row, col, :, dy, dx]
            )


def test_training_scores_only_masked_rgb_values_and_adds_encoder_auxiliary_once(
    pretrainer, monkeypatch
):
    images = torch.randn(2, 3, 32, 32)
    mask = pretrainer.spatial_mask(images, deterministic=True)
    monkeypatch.setattr(
        pretrainer, "spatial_mask", lambda inputs, *, deterministic: mask
    )
    auxiliary = torch.tensor(0.375, requires_grad=True)
    pretrainer.encoder.transformer.register_forward_hook(
        lambda module, args, encoded: replace(encoded, loss=auxiliary)
    )
    logged = {}
    monkeypatch.setattr(
        pretrainer, "log_dict", lambda values, **kwargs: logged.update(values)
    )
    prediction = pretrainer(images)
    # Source and class labels do not enter the pretraining objective.
    loss = pretrainer.training_step((images, object(), object()), 0)
    expected = (prediction - images).abs().masked_select(mask).mean()
    torch.testing.assert_close(logged["train/reconstruction_loss"], expected)
    torch.testing.assert_close(loss, expected + auxiliary)
    loss.backward()
    assert auxiliary.grad.item() == 1
    assert pretrainer.decoder.weight.grad.abs().sum() > 0
    assert any(
        p.grad is not None and p.grad.abs().sum() > 0
        for p in pretrainer.encoder.patch.parameters()
    )
    checkpoint = {}
    pretrainer.on_save_checkpoint(checkpoint)
    assert checkpoint["emperor_pretraining_task"] == "masked-image-pretraining"


def test_validation_weights_partial_and_empty_batches_by_scored_rgb_values(
    pretrainer, monkeypatch
):
    observed = []
    # Hold the prediction fixed to isolate metric aggregation from router behavior.
    monkeypatch.setattr(
        pretrainer, "reconstruct", lambda images, mask: (torch.zeros_like(images), None)
    )
    monkeypatch.setattr(
        pretrainer,
        "log_dict",
        lambda values, **options: observed.append((values, options)),
    )
    images = torch.randn(3, 3, 32, 32)
    with torch.no_grad():
        whole = pretrainer.validation_step((images,), 0)
        first = pretrainer.validation_step((images[:2],), 0)
        last = pretrainer.validation_step((images[2:],), 1)
        empty = pretrainer.validation_step((images[:0],), 2)
    torch.testing.assert_close(whole, (first * 2 + last) / 3)
    assert empty.item() == 0
    for (metrics, log_options), count in zip(observed, (3, 2, 1, 0), strict=True):
        assert set(metrics) == {
            "validation/reconstruction_loss",
            "validation/auxiliary_loss",
            "validation/loss",
        }
        assert log_options["batch_size"] == count * 512 * 3
        assert (
            log_options["sync_dist"]
            and log_options["on_epoch"]
            and not log_options["on_step"]
        )


def test_training_empty_rank_contributes_zero_gradient(pretrainer, monkeypatch):
    # Simulate another rank supplying one real image in an otherwise empty local tail.
    bias = pretrainer.decoder.bias
    monkeypatch.setattr(
        pretrainer,
        "reconstruct",
        lambda images, mask: (images + bias.mean(), bias.sum()),
    )
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 2)
    monkeypatch.setattr(
        torch.distributed, "all_reduce", lambda count: count.add_(512 * 3)
    )
    monkeypatch.setattr(pretrainer, "log_dict", lambda *args, **kwargs: None)
    loss = pretrainer.training_step((torch.empty(0, 3, 32, 32),), 0)
    assert loss.item() == 0
    loss.backward()
    torch.testing.assert_close(bias.grad, torch.zeros_like(bias))
