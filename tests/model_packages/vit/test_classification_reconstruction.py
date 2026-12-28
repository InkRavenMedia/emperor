"""The four ViT encoders expose the same joint image task and independent heads."""

import json

import pytest
import torch
from torch.nn.functional import cross_entropy

from emperor.augmentations.adaptive_parameters import (
    AdaptiveLinearLayerConfig,
    MatrixWeightsMixtureConfig,
)
from emperor.datasets.image.classification import (
    MIXED_IMAGE_CLASS_SOURCE_NAMES,
    MIXED_IMAGE_LABELED_SOURCE_NAMES,
    Cifar10,
    MixedImagePretrainingExtended,
)
from emperor.experiments import (
    ExperimentTask,
    ImageClassificationReconstructionObjective,
)
from emperor.experiments.classifier import RECONSTRUCTION_HEAD_FIELDS, ImageHeadOptions
from emperor.layers import WeightedResidualConfig
from model_runtime.inspection import configuration_schema
from model_runtime.packages import RuntimeDefaultsError
from model_runtime.runs import RunRequest, plan_runs
from models.catalog import model_package
from tests.model_packages.test_image_head_adaptive_config import _adaptive_config
from tests.model_packages.test_soft_moe_cli import cli_values

TASK = ExperimentTask.IMAGE_CLASSIFICATION_RECONSTRUCTION
REFERENCE = "vit/expert_linear_adaptive"
PACKAGES = ("vit/linear", "vit/linear_adaptive", "vit/expert_linear", REFERENCE)
ENCODER = {
    "cluster_flag": False,
    "hidden_dim": 8,
    "stack_num_layers": 1,
    "attn_num_heads": 2,
    "image_patch_size": 8,
    "image_patch_stride": 6,
}


@pytest.fixture(scope="module", params=PACKAGES)
def package(request):
    return model_package(request.param)


@pytest.fixture(scope="module")
def reference_fields():
    schema = configuration_schema(model_package(REFERENCE))
    return {field.key: field for field in schema.fields}


def test_joint_task_registration_and_default_dataset(package):
    assert package.default_experiment_task is ExperimentTask.IMAGE_CLASSIFICATION
    assert package.dataset_metadata == model_package(REFERENCE).dataset_metadata
    assert package.dataset_options_for_task(TASK) == [MixedImagePretrainingExtended]
    request = RunRequest(
        presets=("baseline",), datasets=(), experiment_task=TASK.command_name
    )
    (run,) = plan_runs(package, request).runs
    assert run.experiment_task == TASK.command_name
    assert run.dataset == "MixedImagePretrainingExtended"
    with pytest.raises(ValueError, match="Cifar10 is not registered"):
        package.build_configuration(experiment_task=TASK, dataset=Cifar10)


def test_joint_inspection_fields_match_reference_including_visibility(
    package, reference_fields
):
    keys = {
        "OBJECTIVE",
        "CLASSIFIER_HEAD_OPTION",
        "CLASSIFIER_HEAD_BANK_SIZE",
        "RECONSTRUCTION_LOSS_WEIGHT",
        "MASK_RATIO",
        "MASK_BLOCK_SIZE",
        "MIXED_IMAGE_SOURCES",
        *(name.upper() for name in RECONSTRUCTION_HEAD_FIELDS),
    }
    fields = {field.key: field for field in configuration_schema(package).fields}
    assert keys <= fields.keys()
    for key in keys:
        # Field equality includes CLI spelling, type, choices, help and applicability.
        assert fields[key] == reference_fields[key]
    assert fields["OBJECTIVE"].choices == ("CLASSIFICATION", "RECONSTRUCTION", "BOTH")
    assert fields["OBJECTIVE"].default == "BOTH"
    assert fields["CLASSIFIER_HEAD_BANK_SIZE"].default == 12
    assert fields["RECONSTRUCTION_HEAD_BANK_SIZE"].default is None
    assert fields["RECONSTRUCTION_LOSS_WEIGHT"].default == 1.0
    assert fields["MASK_BLOCK_SIZE"].default == 4
    assert fields["MASK_RATIO"].default == 0.5
    reconstruction = ("RECONSTRUCTION", "BOTH")
    for key, objectives in {
        "CLASSIFIER_HEAD_OPTION": ("CLASSIFICATION", "BOTH"),
        "RECONSTRUCTION_HEAD_OPTION": reconstruction,
        "MASK_RATIO": reconstruction,
        "MASK_BLOCK_SIZE": reconstruction,
        "RECONSTRUCTION_LOSS_WEIGHT": ("BOTH",),
    }.items():
        (condition,) = fields[key].applicable_when
        assert (condition.key, condition.values) == ("OBJECTIVE", objectives)
    for head in ("CLASSIFIER", "RECONSTRUCTION"):
        selector = f"{head}_HEAD_OPTION"
        assert fields[selector].choices == ("LINEAR", "ADAPTIVE_LINEAR")
        assert fields[selector].default == "LINEAR"
        (condition,) = fields[f"{head}_HEAD_BANK_SIZE"].applicable_when
        assert (condition.key, condition.values) == (selector, ("ADAPTIVE_LINEAR",))
    if package.catalog_key == "vit/linear":
        assert {"WEIGHT_OPTION_FLAG", "WEIGHT_OPTION", "ATTENTION_OPTION"}.isdisjoint(
            fields
        )


@pytest.mark.parametrize(
    "key,value",
    [
        ("classifier_head_bank_size", 0),
        ("reconstruction_head_bank_size", 0),
        ("reconstruction_head_matrix_scorer_depth", 0),
        ("reconstruction_head_bias_generator_depth", 0),
        ("reconstruction_loss_weight", 0.0),
        ("mask_ratio", 1.0),
        ("mask_block_size", 0),
    ],
)
def test_joint_task_rejects_invalid_controls(package, key, value):
    with pytest.raises((RuntimeDefaultsError, ValueError), match=key):
        overrides = package.runtime_defaults_spec.parse_overrides(
            {
                "classifier_head_option": "ADAPTIVE_LINEAR",
                "reconstruction_head_option": "ADAPTIVE_LINEAR",
                key: value,
            }
        )
        package.build_configuration(experiment_task=TASK, config_overrides=overrides)


def test_joint_cli_accepts_a_native_reconstruction_head_and_source_selection(package):
    adaptive = _adaptive_config("SEQUENCE", 3)
    adaptive["weight_config"] = {"type": "MatrixWeightsMixtureConfig", "num_experts": 7}
    options = cli_values(
        package,
        [
            "--experiment-task",
            TASK.command_name,
            "--mixed-image-sources",
            ",".join(MIXED_IMAGE_LABELED_SOURCE_NAMES),
            "--classifier-head-option",
            "ADAPTIVE_LINEAR",
            "--classifier-head-bank-size",
            "3",
            "--reconstruction-head-option",
            "ADAPTIVE_LINEAR",
            "--reconstruction-head-adaptive-config",
            json.dumps(adaptive),
        ],
    )
    config = package.build_configuration(
        experiment_task=TASK, config_overrides=ENCODER | options
    )
    assert config.source_names == MIXED_IMAGE_LABELED_SOURCE_NAMES
    assert config.classifier_head_bank_size == 3
    assert config.reconstruction_head_bank_size == 7
    network = package.build_model(config).network
    classifier = network.classifier.adaptive_behaviour.weight_model
    assert classifier.parameter_bank.shape == (3, 8, 1140)
    head = network.decoder.adaptive_behaviour
    assert head.weight_model.parameter_bank.shape == (7, 8, 192)
    assert head.grouping_config.sequence_length == 25
    with pytest.raises(ValueError, match="both objective uses only"):
        package.build_configuration(
            experiment_task=TASK,
            config_overrides={
                "mixed_image_sources": ",".join(MIXED_IMAGE_CLASS_SOURCE_NAMES)
            },
        )


def test_joint_adaptive_bank_sizes_are_independent(package):
    settings = {
        **ENCODER,
        "classifier_head_option": ImageHeadOptions.ADAPTIVE_LINEAR,
        "reconstruction_head_option": ImageHeadOptions.ADAPTIVE_LINEAR,
    }
    baseline = package.build_configuration(
        experiment_task=TASK, config_overrides=settings
    )
    assert baseline.classifier_head_bank_size == 12
    assert baseline.reconstruction_head_bank_size == 48
    for changed, unchanged in (
        ("classifier", "reconstruction"),
        ("reconstruction", "classifier"),
    ):
        updated = package.build_configuration(
            experiment_task=TASK,
            config_overrides=settings | {f"{changed}_head_bank_size": 5},
        )
        assert updated.experiment_config == baseline.experiment_config
        fixed_head = f"{unchanged}_head_config"
        assert getattr(updated, fixed_head) == getattr(baseline, fixed_head)
        head = getattr(updated, f"{changed}_head_config")
        assert head.adaptive_augmentation_config.weight_config.num_experts == 5


def _assert_gradient(parameter):
    gradient = parameter.grad
    assert gradient is not None
    assert gradient.isfinite().all() and gradient.count_nonzero()


def _check_head(head, option, bank_size, output_dim):
    if option is ImageHeadOptions.LINEAR:
        assert not hasattr(head, "adaptive_behaviour")
        _assert_gradient(
            head.weight if isinstance(head, torch.nn.Linear) else head.weight_params
        )
        return
    weight = head.adaptive_behaviour.weight_model
    assert isinstance(weight.cfg, MatrixWeightsMixtureConfig)
    assert weight.parameter_bank.shape == (bank_size, 8, output_dim)
    assert weight.model.output_dim == bank_size
    _assert_gradient(weight.parameter_bank)


def _check_loss_and_gradients(model, objective, classifier, decoder):
    classify = (
        objective is not ImageClassificationReconstructionObjective.RECONSTRUCTION
    )
    reconstruct = (
        objective is not ImageClassificationReconstructionObjective.CLASSIFICATION
    )
    network = model.network
    assert (network.classifier is not None) == classify
    assert (network.decoder is not None) == reconstruct
    images = torch.randn(2, 3, 32, 32)
    source_ids, labels = torch.tensor([0, 5]), torch.tensor([1, 999])
    if not classify:
        # Reconstruction must also process an unlabeled STL10 image.
        source_ids[1], labels[1] = 6, -1

    calls = []
    encoder_inputs = []
    with (
        network.register_forward_hook(
            lambda _, args, kwargs, output: calls.append((kwargs.get("mask"), output)),
            with_kwargs=True,
        ),
        network.encoder.patch.register_forward_pre_hook(
            lambda _, args: encoder_inputs.append(args[0])
        ),
    ):
        loss = model.training_step((images, source_ids, labels), 0)
    ((mask, (logits, prediction, auxiliary)),) = calls
    (encoded_images,) = encoder_inputs
    expected = (
        images.new_zeros(()) if auxiliary is None else auxiliary.detach().reshape(())
    )
    if classify:
        assert logits.shape == (2, 1140)
        assert logits.isfinite().all()
        expected = expected + cross_entropy(logits.detach(), torch.tensor([1, 1139]))
    else:
        assert logits is None
    if reconstruct:
        assert mask.shape == (2, 1, 32, 32) and mask.dtype == torch.bool
        assert (mask.sum((1, 2, 3)) == 256).all()
        blocks = mask.unfold(2, 8, 8).unfold(3, 8, 8)
        assert (blocks == blocks[..., :1, :1]).all()
        torch.testing.assert_close(encoded_images, images.masked_fill(mask, 0))
        assert prediction.shape == images.shape and prediction.isfinite().all()
        masked_mae = (prediction.detach() - images).masked_select(mask).abs().mean()
        expected = expected + (0.375 if classify else 1.0) * masked_mae
    else:
        assert mask is prediction is None
        torch.testing.assert_close(encoded_images, images)
    assert loss.isfinite()
    torch.testing.assert_close(loss, expected)
    loss.backward()
    for stage in (network.encoder.patch, network.encoder.transformer):
        gradients = [p.grad for p in stage.parameters() if p.grad is not None]
        assert gradients and all(grad.isfinite().all() for grad in gradients)
        assert any(grad.count_nonzero() for grad in gradients)
    if classify:
        _check_head(network.classifier, classifier, 12, 1140)
    if reconstruct:
        _check_head(network.decoder, decoder, 64, 192)
    return images, mask


@pytest.mark.parametrize("objective", list(ImageClassificationReconstructionObjective))
def test_joint_task_objectives_and_strict_checkpoint_replay(package, objective):
    overrides = package.runtime_defaults_spec.parse_overrides(
        {
            **ENCODER,
            "objective": objective.value,
            "classifier_head_option": "ADAPTIVE_LINEAR",
            "reconstruction_head_option": "ADAPTIVE_LINEAR",
            "reconstruction_head_bank_size": 64,
            "reconstruction_loss_weight": 0.375,
            "mask_ratio": 0.25,
            "mask_block_size": 8,
        }
    )
    config = package.build_configuration(
        experiment_task=TASK, config_overrides=overrides
    )
    assert config.objective is objective
    assert config.source_names == (
        MIXED_IMAGE_LABELED_SOURCE_NAMES
        if objective is ImageClassificationReconstructionObjective.BOTH
        else MIXED_IMAGE_CLASS_SOURCE_NAMES
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(7)
        model = package.build_model(config).train()
        adaptive = ImageHeadOptions.ADAPTIVE_LINEAR
        images, mask = _check_loss_and_gradients(model, objective, adaptive, adaptive)
        model.eval()
        checkpoint = {"state_dict": model.state_dict()}
        model.on_save_checkpoint(checkpoint)
        restored = package.build_model(config).eval()
        restored.on_load_checkpoint(checkpoint)
        restored.load_state_dict(checkpoint["state_dict"], strict=True)
        with torch.no_grad():
            torch.testing.assert_close(
                restored(images, mask=mask), model(images, mask=mask)
            )


def test_joint_validation_uses_clean_classification_and_masked_reconstruction(package):
    config = package.build_configuration(experiment_task=TASK, config_overrides=ENCODER)
    model = package.build_model(config).eval()
    images = torch.randn(2, 3, 32, 32)
    mask = model.network.spatial_mask(images, deterministic=True)
    views = []
    with (
        torch.no_grad(),
        model.network.encoder.patch.register_forward_pre_hook(
            lambda _, args: views.append(args[0])
        ),
    ):
        loss = model.validation_step(
            (images, torch.tensor([0, 5]), torch.tensor([1, 999])), 0
        )
    assert loss.isfinite()
    clean, masked = views
    torch.testing.assert_close(clean, images)
    torch.testing.assert_close(masked, images.masked_fill(mask, 0))


@pytest.mark.parametrize("classifier", list(ImageHeadOptions))
@pytest.mark.parametrize("decoder", list(ImageHeadOptions))
def test_joint_head_combinations_preserve_the_native_encoder(
    package, classifier, decoder
):
    flags = [
        "--experiment-task",
        TASK.command_name,
        "--objective",
        "both",
        "--classifier-head-option",
        classifier.name,
        "--classifier-head-bank-size",
        "12",
        "--reconstruction-head-option",
        decoder.name,
        "--reconstruction-head-bank-size",
        "64",
        "--reconstruction-loss-weight",
        "0.375",
        "--mask-ratio",
        "0.25",
        "--mask-block-size",
        "8",
    ]
    if decoder is ImageHeadOptions.ADAPTIVE_LINEAR:
        flags.extend(
            [
                "--reconstruction-head-matrix-scorer-depth",
                "3",
                "--reconstruction-head-bias-generator-depth",
                "2",
                "--reconstruction-head-residual-option",
                "WEIGHTED",
                "--reconstruction-head-bias-option",
                "GENERATED",
            ]
        )
    settings = ENCODER | cli_values(package, flags)
    config = package.build_configuration(
        experiment_task=TASK, config_overrides=settings
    )
    ordinary = package.build_configuration(dataset=Cifar10, config_overrides=ENCODER)
    assert config.sequence_length == 26
    for field in (
        "patch_config",
        "positional_embedding_config",
        "encoder_config",
        "encoder_output_normalization",
    ):
        assert getattr(config.experiment_config, field) == getattr(
            ordinary.experiment_config, field
        )
    assert config.classifier_head_option is classifier
    assert config.reconstruction_head_option is decoder
    if decoder is ImageHeadOptions.ADAPTIVE_LINEAR:
        assert isinstance(config.reconstruction_head_config, AdaptiveLinearLayerConfig)
        augmentation = config.reconstruction_head_config.adaptive_augmentation_config
        for component, depth in (
            (augmentation.weight_config, 3),
            (augmentation.bias_config, 2),
        ):
            assert component.model_config.num_layers == depth
            assert isinstance(
                component.model_config.layer_config.residual_config,
                WeightedResidualConfig,
            )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(23)
        model = package.build_model(config).train()
        network = model.network
        assert set(network.classifier.parameters()).isdisjoint(
            network.decoder.parameters()
        )
        _check_loss_and_gradients(model, config.objective, classifier, decoder)
