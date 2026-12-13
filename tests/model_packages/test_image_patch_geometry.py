"""Verify the image patch contract through native classifiers and decoders."""

from dataclasses import fields, replace
from typing import Any

import pytest
import torch
from torch.nn import functional as F

from emperor.config import ModelConfig
from emperor.convs import Conv2dLayerConfig
from emperor.datasets.image.classification import Cifar10, Mnist
from emperor.experiments import ExperimentTask, experiment_task_name
from emperor.layers import MirroredLayerStackConfig
from emperor.patch import ConvPatchEmbeddingConfig, LinearPatchEmbeddingConfig
from model_runtime.packages import ModelPackage
from models.catalog import model_package
from models.mlp_mixer.linear.experiment_config import ExperimentConfig as MixerStages
from models.vit.expert_linear_adaptive.experiment_config import (
    ExperimentConfig as ExpertStages,
)
from models.vit.linear.experiment_config import ExperimentConfig as ViTStages
from tests.model_packages.test_soft_moe_cli import cli_values

CLASSIFY = ExperimentTask.IMAGE_CLASSIFICATION
PRETRAIN = ExperimentTask.MASKED_IMAGE_PRETRAINING
JOINT = ExperimentTask.IMAGE_CLASSIFICATION_RECONSTRUCTION
JOINT_PACKAGE = "vit/expert_linear_adaptive"
PLAIN = ("vit/linear", "mlp_mixer/linear")
PACKAGES = (*PLAIN, JOINT_PACKAGE, "mlp_mixer/expert_linear_adaptive")
EXPANSION: dict[str, object] = {
    "sequence_expansion_flag": True,
    "sequence_expansion_max_new_tokens": 2,
    "sequence_expansion_model_option": "LINEAR",
    "sequence_expansion_model_bias_flag": True,
}


def _package(name: str) -> ModelPackage:
    package = model_package(name)
    assert package is not None
    return package


def _configuration(
    name: str,
    task: ExperimentTask,
    dataset: type[Any] = Cifar10,
    via_cli: bool = False,
    /,
    **settings: object,
) -> ModelConfig:
    package = _package(name)
    options: dict[str, object] = {
        "hidden_dim": 8,
        "stack_num_layers": 1,
        "image_patch_size": 8,
        "image_patch_stride": 8,
    }
    if name == JOINT_PACKAGE:
        options["cluster_flag"] = False
    options.update(settings)
    if via_cli:
        arguments = ["--experiment-task", experiment_task_name(task)]
        for key, value in options.items():
            text = str(value)
            if isinstance(value, bool) or key == "image_patch_embedding":
                text = text.lower()
            arguments.extend(("--" + key.replace("_", "-"), text))
        overrides = cli_values(package, arguments)
    else:
        overrides = package.runtime_defaults_spec.parse_overrides(options)
    return package.build_configuration(
        experiment_task=task,
        config_overrides=overrides,
        dataset=None if task is JOINT else dataset,
    )


def _forward(
    name: str, config: ModelConfig, images: torch.Tensor
) -> (
    torch.Tensor | tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]
):
    model = _package(name).build_model(config).cpu().eval()
    with torch.no_grad():
        return model(images)


@pytest.mark.parametrize(
    ("name", "task"),
    [(name, task) for name in PACKAGES for task in (CLASSIFY, PRETRAIN)]
    + [(JOINT_PACKAGE, JOINT)],
)
@pytest.mark.parametrize("embedding", ["LINEAR", "CNN"])
@pytest.mark.parametrize("expand", [False, True])
@pytest.mark.parametrize("via_cli", [False, True], ids=["api", "cli"])
def test_expansion_requires_a_readout_that_accepts_extra_tokens(
    name: str, task: ExperimentTask, embedding: str, expand: bool, via_cli: bool
) -> None:
    settings: dict[str, object] = {"image_patch_embedding": embedding}
    if expand:
        settings.update(EXPANSION)
    if expand and task is not CLASSIFY:
        with pytest.raises(ValueError, match="sequence expansion"):
            _configuration(name, task, Cifar10, via_cli, **settings)
        return

    config = _configuration(name, task, Cifar10, via_cli, **settings)
    images = torch.linspace(0, 1, 2 * 3 * 32 * 32).reshape(2, 3, 32, 32)
    result = _forward(name, config, images)
    if task is JOINT:
        assert isinstance(result, tuple)
        logits, reconstructed, _ = result
        assert logits is not None
        assert logits.shape[0] == len(images) and logits.isfinite().all()
        result = reconstructed
    if isinstance(result, tuple):
        result = result[0]
    assert result is not None
    assert result.shape == ((2, 10) if task is CLASSIFY else images.shape)
    assert result.isfinite().all()


@pytest.mark.parametrize("name", PLAIN)
@pytest.mark.parametrize("embedding", ["linear", "cnn"])
@pytest.mark.parametrize(
    ("size", "stride", "uncovered"), [(7, 7, 0), (4, 3, 0), (5, 3, 108), (4, 6, 384)]
)
def test_coverage_is_required_only_for_reconstruction(
    name: str, embedding: str, size: int, stride: int, uncovered: int
) -> None:
    options: dict[str, object] = {
        "image_patch_size": size,
        "image_patch_stride": stride,
        "image_patch_embedding": embedding,
    }
    x = torch.ones(1, 1, 28, 28)
    windows = F.unfold(x, size, stride=stride)
    coverage = F.fold(windows, (28, 28), size, stride=stride)
    assert (coverage == 0).sum().item() == uncovered
    if uncovered:
        with pytest.raises(ValueError, match=f"{uncovered} pixels uncovered"):
            _configuration(name, PRETRAIN, Mnist, True, **options)
        classifier = _configuration(name, CLASSIFY, Mnist, True, **options)
        logits = _forward(name, classifier, x)
        assert isinstance(logits, torch.Tensor) and logits.shape == (1, 10)
        return
    config = _configuration(name, PRETRAIN, Mnist, True, **options)
    result = _forward(name, config, x)
    assert isinstance(result, torch.Tensor)
    assert result.shape == x.shape and result.isfinite().all()


@pytest.mark.parametrize("objective", ["both", "reconstruction"])
def test_joint_objectives_use_the_actual_image_dimensions(objective: str) -> None:
    options: dict[str, object] = {"image_patch_stride": 3, "objective": objective}
    with pytest.raises(ValueError, match="63 pixels uncovered"):
        _configuration(JOINT_PACKAGE, JOINT, image_patch_size=4, **options)
    config = _configuration(JOINT_PACKAGE, JOINT, image_patch_size=5, **options)
    x = torch.ones(1, 3, 32, 32)
    result = _forward(JOINT_PACKAGE, config, x)
    assert isinstance(result, tuple)
    _, reconstruction, _ = result
    assert reconstruction is not None
    assert reconstruction.shape == x.shape and reconstruction.isfinite().all()


def test_classification_only_allows_gaps_and_expansion_in_joint_package() -> None:
    config = _configuration(
        JOINT_PACKAGE,
        JOINT,
        objective="classification",
        image_patch_size=4,
        image_patch_stride=3,
        **EXPANSION,
    )
    result = _forward(JOINT_PACKAGE, config, torch.ones(1, 3, 32, 32))
    assert isinstance(result, tuple)
    logits, reconstruction, _ = result
    assert logits is not None
    assert logits.isfinite().all()
    assert reconstruction is None


@pytest.mark.parametrize(
    "settings",
    [
        {"cluster_flag": True},
        {
            "recurrent_flag": True,
            "recurrent_max_steps": 2,
            "recurrent_initial_iterations": 2,
        },
        {
            "cluster_flag": True,
            "recurrent_flag": True,
            "recurrent_max_steps": 2,
            "recurrent_initial_iterations": 2,
        },
    ],
)
def test_expansion_inside_an_encoder_wrapper_is_rejected_at_setup(
    settings: dict[str, object],
) -> None:
    with pytest.raises(ValueError, match="sequence expansion"):
        _configuration(JOINT_PACKAGE, PRETRAIN, **settings, **EXPANSION)


@pytest.mark.parametrize("name", PLAIN)
@pytest.mark.parametrize("mirrored", [False, True])
@pytest.mark.parametrize(
    ("kernel", "padding", "field", "effective_padding"), [(2, 0, 4, 0), (3, 1, 7, 3)]
)
def test_multilayer_decoder_uses_effective_stride_and_padding(
    name: str,
    mirrored: bool,
    kernel: int,
    padding: int,
    field: int,
    effective_padding: int,
) -> None:
    config = _configuration(
        name,
        PRETRAIN,
        Mnist,
        image_patch_size=4,
        image_patch_stride=4,
        image_patch_embedding="CNN",
    )
    stages = config.experiment_config
    assert isinstance(stages, (ViTStages, MixerStages))
    patch = stages.patch_config
    assert isinstance(patch, ConvPatchEmbeddingConfig)
    stack = patch.conv_stack_config
    assert stack is not None
    layer = stack.layer_config
    assert layer is not None
    assert isinstance(layer.layer_model_config, Conv2dLayerConfig)
    conv = replace(
        layer.layer_model_config, kernel_size=kernel, stride=2, padding=padding
    )
    stack = replace(
        stack,
        num_layers=1 if mirrored else 2,
        layer_config=replace(layer, layer_model_config=conv),
    )
    if mirrored:
        stack = MirroredLayerStackConfig(
            **{f.name: getattr(stack, f.name) for f in fields(stack) if f.init}
        )
    patch = replace(patch, patch_size=field, conv_stack_config=stack)
    config = replace(
        config,
        experiment_config=replace(stages, patch_config=patch),
        output_dim=field**2,
    )
    model = _package(name).build_model(config).eval()
    images = torch.linspace(0, 1, 28**2).reshape(1, 1, 28, 28)
    windows: list[torch.Tensor] = []

    def capture(
        _module: torch.nn.Module,
        _inputs: tuple[torch.Tensor, ...],
        output: torch.Tensor,
    ) -> None:
        windows.append(output)

    with (
        torch.no_grad(),
        model.decoder.register_forward_hook(capture),
    ):
        restored = model(images)
    (decoded,) = windows
    assert decoded.shape == (1, 7 * 7, field**2)
    expected_sum = F.fold(
        decoded.transpose(1, 2), (28, 28), field, padding=effective_padding, stride=4
    )
    counts = F.fold(
        torch.ones_like(decoded).transpose(1, 2),
        (28, 28),
        field,
        padding=effective_padding,
        stride=4,
    )
    torch.testing.assert_close(restored, expected_sum / counts)


@pytest.mark.parametrize("embedding", ["LINEAR", "CNN"])
def test_vit_requires_an_explicit_prefix_before_allocating_the_projection(
    embedding: str,
) -> None:
    name = "vit/linear"
    config = _configuration(name, CLASSIFY, image_patch_embedding=embedding)
    stages = config.experiment_config
    assert isinstance(stages, ViTStages)
    patch = stages.patch_config
    assert patch is not None
    assert patch.class_token_flag is True
    disabled = replace(patch, class_token_flag=False)
    invalid = replace(config, experiment_config=replace(stages, patch_config=disabled))
    state = torch.get_rng_state()
    with pytest.raises(ValueError, match="class token"):
        _package(name).build_model(invalid)
    assert torch.equal(torch.get_rng_state(), state)


@pytest.mark.parametrize("task", [PRETRAIN, JOINT])
def test_mutated_decoder_inputs_are_revalidated_before_build(
    task: ExperimentTask,
) -> None:
    config = _configuration(JOINT_PACKAGE, task)
    classifier = _configuration(JOINT_PACKAGE, CLASSIFY, **EXPANSION)
    stages = config.experiment_config
    assert isinstance(stages, ExpertStages)
    assert isinstance(classifier.experiment_config, ExpertStages)
    encoder = stages.encoder_config
    stages.encoder_config = classifier.experiment_config.encoder_config
    state = torch.get_rng_state()
    with pytest.raises(ValueError, match="sequence expansion"):
        _package(JOINT_PACKAGE).build_model(config)
    assert torch.equal(torch.get_rng_state(), state)
    stages.encoder_config = encoder
    assert isinstance(stages.patch_config, LinearPatchEmbeddingConfig)
    stages.patch_config.stride = 7
    with pytest.raises(ValueError, match="uncovered"):
        _package(JOINT_PACKAGE).build_model(config)
    assert torch.equal(torch.get_rng_state(), state)
    stages.patch_config = None
    with pytest.raises(TypeError, match="patch embedding"):
        _package(JOINT_PACKAGE).build_model(config)
    assert torch.equal(torch.get_rng_state(), state)


@pytest.mark.parametrize(("height", "width"), [(29, 28), (28, 29)])
def test_unexpected_images_with_the_same_grid_must_still_cover_both_axes(
    height: int, width: int
) -> None:
    config = _configuration(
        "vit/linear", PRETRAIN, Mnist, image_patch_size=7, image_patch_stride=7
    )
    with pytest.raises(ValueError, match=f"28 pixels uncovered.*{height}x{width}"):
        _forward("vit/linear", config, torch.ones(1, 1, height, width))
