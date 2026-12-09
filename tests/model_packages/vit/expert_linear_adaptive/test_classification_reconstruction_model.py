import pytest
import torch

from emperor.datasets.image.classification import (
    MIXED_IMAGE_CLASS_SOURCE_NAMES,
    MIXED_IMAGE_LABELED_SOURCE_NAMES,
)
from emperor.experiments import ExperimentTask
from models.catalog import model_package


def _build_model(class_bank=3, rgb_bank=5, **settings):
    package = model_package("vit/expert_linear_adaptive")
    overrides = package.runtime_defaults_spec.parse_overrides(
        {
            "cluster_flag": False,
            "hidden_dim": 8,
            "stack_num_layers": 1,
            "image_patch_size": 5,
            "image_patch_stride": 3,
            "classifier_head_option": "ADAPTIVE_LINEAR",
            "classifier_head_bank_size": class_bank,
            "reconstruction_head_option": "ADAPTIVE_LINEAR",
            "reconstruction_head_bank_size": rgb_bank,
            **settings,
        }
    )
    config = package.build_configuration(
        experiment_task=ExperimentTask.IMAGE_CLASSIFICATION_RECONSTRUCTION,
        config_overrides=overrides,
    )
    return package.build_model(config)


def _parameter_shapes(model):
    return {name: parameter.shape for name, parameter in model.named_parameters()}


def test_head_bank_sizes_change_only_their_own_bank_and_scorer_width():
    baseline = _build_model()
    classifier = baseline.network.classifier.adaptive_behaviour.weight_model
    reconstruction = baseline.network.decoder.adaptive_behaviour.weight_model
    assert classifier.parameter_bank.shape == (3, 8, 1140)
    assert classifier.model.output_dim == 3
    assert reconstruction.parameter_bank.shape == (5, 8, 75)
    assert reconstruction.model.output_dim == 5

    baseline_shapes = _parameter_shapes(baseline)
    for model, head, new_size in (
        (_build_model(class_bank=4), "classifier", 4),
        (_build_model(rgb_bank=6), "decoder", 6),
    ):
        shapes = _parameter_shapes(model)
        assert shapes.keys() == baseline_shapes.keys()
        changed = {name for name in shapes if shapes[name] != baseline_shapes[name]}
        path = f"network.{head}.adaptive_behaviour.weight_model"
        bank = f"{path}.parameter_bank"
        assert shapes[bank] == (new_size, *baseline_shapes[bank][1:])
        assert changed - {bank}
        assert all(name.startswith(f"{path}.model.") for name in changed - {bank})
        assert (
            getattr(
                model.network, head
            ).adaptive_behaviour.weight_model.model.output_dim
            == new_size
        )


def test_joint_training_masks_once_and_backpropagates_through_real_heads(monkeypatch):
    torch.manual_seed(71)
    model = _build_model().train()
    images = torch.randn(2, 3, 32, 32)
    mask = model.network.spatial_mask(images, deterministic=True)
    monkeypatch.setattr(model.network, "spatial_mask", lambda *args, **kwargs: mask)
    received = []
    with model.network.encoder.patch.register_forward_pre_hook(
        lambda _module, args: received.append(args[0])
    ):
        loss = model.training_step(
            (images, torch.tensor([0, 5]), torch.tensor([1, 999])), 0
        )

    (encoder_input,) = received
    torch.testing.assert_close(encoder_input, images.masked_fill(mask, 0))
    assert loss.isfinite()
    loss.backward()
    for head in (model.network.classifier, model.network.decoder):
        gradient = head.adaptive_behaviour.weight_model.parameter_bank.grad
        assert gradient.isfinite().all() and gradient.abs().sum() > 0
    assert any(
        parameter.grad is not None
        and parameter.grad.isfinite().all()
        and parameter.grad.abs().sum() > 0
        for parameter in model.network.encoder.patch.parameters()
    )


def test_joint_source_override_must_match_the_six_labeled_sources():
    model = _build_model(mixed_image_sources=",".join(MIXED_IMAGE_LABELED_SOURCE_NAMES))
    assert model.cfg.source_names == MIXED_IMAGE_LABELED_SOURCE_NAMES
    with pytest.raises(ValueError, match="both objective uses only"):
        _build_model(mixed_image_sources=",".join(MIXED_IMAGE_CLASS_SOURCE_NAMES))


def test_classification_only_exposes_clean_images_to_the_encoder():
    classifier = _build_model(
        objective="classification", classifier_head_option="LINEAR", mask_block_size=32
    ).eval()
    assert classifier.network.decoder is None
    images = torch.ones(1, 3, 32, 32)
    received = []
    with classifier.network.encoder.patch.register_forward_pre_hook(
        lambda _module, args: received.append(args[0])
    ):
        logits, reconstruction, _ = classifier(images)
    assert logits.shape == (1, 1140)
    assert reconstruction is None
    (encoder_input,) = received
    torch.testing.assert_close(encoder_input, images)
    with pytest.raises(ValueError, match="requires a reconstruction-enabled objective"):
        classifier(images, mask=torch.ones((1, 1, 32, 32), dtype=torch.bool))
