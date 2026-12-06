import pytest
import torch

from emperor.datasets.image.classification import (
    JointImageBatch,
    JointImageClassificationWithSVHN,
    Mnist,
)
from emperor.experiments import ExperimentTask
from models.catalog import model_package
from tests.model_packages.test_mixed_image_packages import (
    _IMAGE_PACKAGES,
    _small_config,
)


@pytest.mark.parametrize("name", _IMAGE_PACKAGES)
def test_native_masked_encoder_matches_the_classifiers_pre_head_features(name):
    package = model_package(name)
    options = _small_config(package)
    if "image_patch_size" in options:
        options["image_patch_size"] = 14
    config = package.build_configuration(dataset=Mnist, config_overrides=options)
    classifier = package.build_model(config).eval()
    masked_config = package.build_configuration(
        dataset=Mnist,
        config_overrides=options,
        experiment_task=ExperimentTask.MASKED_IMAGE_PRETRAINING,
    )
    pretrainer = package.build_model(masked_config).eval()
    native_state = classifier.state_dict()
    feature_state = {key: native_state[key] for key in pretrainer.encoder.state_dict()}
    pretrainer.encoder.load_state_dict(feature_state, strict=True)
    assert not hasattr(pretrainer.encoder, "output") and not hasattr(
        pretrainer.encoder, "output_model"
    )

    image = torch.randn(2, 1, 28, 28)
    mask = pretrainer.spatial_mask(image, deterministic=True)
    visible = image.masked_fill(mask, 0)
    head = (
        classifier.output if hasattr(classifier, "output") else classifier.output_model
    )
    received = []

    def capture_head_input(module, args):
        state = args[0]
        hidden = state if isinstance(state, torch.Tensor) else state.hidden
        received.append(hidden.detach().clone())

    head.register_forward_pre_hook(capture_head_input)
    torch.manual_seed(17)
    classifier(visible)
    torch.manual_seed(17)
    features = pretrainer.encoder(visible)
    (native_features,) = received
    hidden = features.hidden
    if hidden.ndim == 3:
        hidden = (
            hidden[:, 0]
            if pretrainer.encoder.patch.class_token_flag
            else hidden.mean(1)
        )
    torch.testing.assert_close(hidden, native_features)

    reconstruction, _ = pretrainer.reconstruct(image, mask)
    assert reconstruction.shape == image.shape
    loss = (reconstruction - image).masked_select(mask).abs().mean()
    assert torch.isfinite(loss)
    loss.backward()
    assert pretrainer.decoder.weight.grad.abs().sum() > 0
    assert any(
        p.grad is not None and p.grad.abs().sum() > 0
        for p in pretrainer.encoder.parameters()
    )
    checkpoint = {}
    pretrainer.on_save_checkpoint(checkpoint)
    assert checkpoint["emperor_pretraining_package"] == name


@pytest.mark.parametrize("name", ["linears/linear", "mlp_mixer/linear", "vit/linear"])
def test_joint_source_batches_reconstruct_the_given_image_channels(name, monkeypatch):
    package = model_package(name)
    config = package.build_configuration(
        dataset=JointImageClassificationWithSVHN,
        config_overrides=_small_config(package),
        experiment_task=ExperimentTask.MASKED_IMAGE_PRETRAINING,
    )
    pretrainer = package.build_model(config).eval()
    monkeypatch.setattr(pretrainer, "log_dict", lambda *args, **kwargs: None)
    images = torch.randn(2, 3, 32, 32)
    with torch.no_grad():
        predictions = pretrainer(images)
        first = pretrainer.validation_step(
            JointImageBatch(images, torch.tensor([2, 4]), "mnist"), 0
        )
        second = pretrainer.validation_step(
            JointImageBatch(images, torch.tensor([0, 8]), "svhn"), 0
        )
    assert predictions.shape == images.shape and torch.isfinite(predictions).all()
    torch.testing.assert_close(first, second)
