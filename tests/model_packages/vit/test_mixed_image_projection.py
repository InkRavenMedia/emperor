import pytest
import torch
from torch.nn.functional import cross_entropy

from emperor.augmentations.adaptive_parameters import MatrixWeightsMixtureConfig
from emperor.datasets.image.classification import (
    Cifar10,
    JointImageClassificationWithSVHN,
    MixedImageClassification,
)
from emperor.layers import ActivationOptions, LayerNormPositionOptions
from emperor.linears import LinearLayerConfig
from model_runtime.inspection import configuration_schema
from models.catalog import model_package
from models.project_cli.main import run_experiment
from tests.model_packages.test_soft_moe_cli import cli_values


@pytest.mark.parametrize("name", ["bert/linear", "gpt/linear", "transformer/linear"])
def test_language_packages_reject_the_mixed_image_task(name):
    package = model_package(name)
    with pytest.raises(ValueError, match="Unknown experiment task"):
        package.resolve_experiment_task("mixed-image-classification")
    with pytest.raises(ValueError, match="Unknown experiment task"):
        package.build_configuration(dataset=MixedImageClassification)
    with pytest.raises(
        (ValueError, TypeError), match="output_weight_mixture_num_experts"
    ):
        package.build_configuration(
            config_overrides={"output_weight_mixture_num_experts": 3}
        )


@pytest.mark.parametrize(
    ("model_name", "output_bank_size", "scorer_depth"),
    [
        ("vit/expert_linear_adaptive", 12, 1),
        ("vit/expert_linear_adaptive", 3, 1),
        ("vit/expert_linear_adaptive", 4, 3),
        ("vit/expert_linear_adaptive_cluster", 4, 3),
    ],
)
def test_mixed_projection_uses_independent_image_conditioned_matrices(
    model_name, output_bank_size, scorer_depth
):
    torch.manual_seed(29)
    package = model_package(model_name)
    options = cli_values(
        package,
        [
            "--weight-option-flag",
            "true",
            "--weight-option",
            "MatrixWeightsMixtureConfig",
            "--weight-mixture-num-experts",
            "64",
            "--output-weight-mixture-num-experts",
            str(output_bank_size),
            "--output-weight-mixture-scorer-num-layers",
            str(scorer_depth),
            "--image-patch-size",
            "16",
            "--stack-num-layers",
            "1",
        ],
    )
    config = package.build_configuration(
        dataset=MixedImageClassification, config_overrides=options
    )
    model = package.build_model(config).eval()
    mixture_type = MatrixWeightsMixtureConfig().registry_owner()
    output_mixture = model.encoder.output.adaptive_behaviour.weight_model
    assert isinstance(output_mixture, mixture_type)
    assert output_mixture.parameter_bank.shape == (
        output_bank_size,
        config.hidden_dim,
        105,
    )
    width = config.hidden_dim
    scorer = list(output_mixture.model.layers)
    dimensions = [(width, width)] * (scorer_depth - 1) + [(width, output_bank_size)]
    assert [(layer.input_dim, layer.output_dim) for layer in scorer] == dimensions
    for layer in scorer[:-1]:
        assert layer.cfg.activation is ActivationOptions.GELU
        assert layer.cfg.layer_norm_position is LayerNormPositionOptions.BEFORE
    assert scorer[-1].cfg.activation is ActivationOptions.DISABLED
    assert scorer[-1].layer_model_config.bias_flag is (scorer_depth == 1)
    encoder_banks = [
        module
        for module in model.encoder.transformer.modules()
        if isinstance(module, mixture_type)
    ]
    assert {module.num_experts for module in encoder_banks} == {64}

    captured = []
    hook = output_mixture.register_forward_hook(
        lambda _, inputs, result: captured.append((*inputs, result))
    )
    output = model(torch.randn(2, 3, 32, 32))
    hook.remove()
    logits = output[0] if isinstance(output, tuple) else output
    assert logits.shape == (2, 105)
    ((base, image_context, weights),) = captured
    assert image_context.shape == (2, config.hidden_dim)
    probabilities = output_mixture.model.forward_hidden(image_context).softmax(-1)
    assert not torch.equal(probabilities[0], probabilities[1])
    expected_update = torch.einsum(
        "bk,kdc->bdc", probabilities, output_mixture.parameter_bank
    )
    torch.testing.assert_close(weights, base + expected_update)
    loss = cross_entropy(logits[:, :5], torch.tensor([0, 3])) + cross_entropy(
        logits[:, 5:], torch.tensor([4, 99])
    )
    loss.backward()
    assert torch.count_nonzero(output_mixture.parameter_bank.grad)
    assert any(torch.count_nonzero(p.grad) for p in output_mixture.model.parameters())


def test_mixed_default_output():
    package = model_package("vit/expert_linear_adaptive")
    field = next(
        field
        for field in configuration_schema(package).fields
        if field.key == "OUTPUT_WEIGHT_MIXTURE_NUM_EXPERTS"
    )
    assert field.default == 12
    assert field.section_path == ("Output Head", "Mixed Image Classification")
    assert field.applicable_when == ()
    mixed = package.build_configuration(dataset=MixedImageClassification)
    head = mixed.experiment_config.output_config
    assert head.output_dim == 105
    assert head.adaptive_augmentation_config.weight_config.num_experts == 12
    assert head.adaptive_augmentation_config.weight_config.model_config.num_layers == 1


def test_print_model_reports_both_score_groups_and_constructed_banks(capsys):
    assert (
        run_experiment(
            [
                "--model-type",
                "vit",
                "--model",
                "expert_linear_adaptive",
                "--experiment-task",
                "mixed-image-classification",
                "--preset",
                "baseline",
                "--print-model",
                "--config",
                "--weight-option-flag",
                "true",
                "--weight-option",
                "MatrixWeightsMixtureConfig",
                "--weight-mixture-num-experts",
                "64",
                "--output-weight-mixture-num-experts",
                "12",
            ]
        )
        == 0
    )
    printed = capsys.readouterr().out
    assert (
        "model: MixedImageClassifier [outputs=5 dataset + 100 local class logits]"
        in printed
    )
    assert "MatrixWeightsMixture [32->32, bank=64 (64 x 32 x 32)]" in printed
    assert "MatrixWeightsMixture [32->105, bank=12 (12 x 32 x 105)]" in printed


@pytest.mark.parametrize("dataset", [JointImageClassificationWithSVHN, Cifar10])
@pytest.mark.parametrize("saved_count", [12, 7])
def test_legacy_config_replay_keeps_plain_output(dataset, saved_count):
    package = model_package("vit/expert_linear_adaptive")
    options = cli_values(
        package,
        [
            "--output-bias-flag",
            "false",
            "--output-weight-mixture-num-experts",
            str(saved_count),
            "--output-weight-mixture-scorer-num-layers",
            "3",
        ],
    )
    legacy = package.build_configuration(dataset=dataset, config_overrides=options)
    assert type(legacy.experiment_config.output_config) is LinearLayerConfig
    assert legacy.experiment_config.output_config.bias_flag is False
    assert (
        package.bind_runtime_defaults({"output_weight_mixture_scorer_num_layers": 3})
        == package.bind_runtime_defaults()
    )
    mixed = package.build_configuration(
        dataset=MixedImageClassification, config_overrides=options
    )
    mixed_head = mixed.experiment_config.output_config
    assert mixed_head.bias_flag is False
    assert (
        mixed_head.adaptive_augmentation_config.weight_config.num_experts == saved_count
    )
    assert (
        mixed_head.adaptive_augmentation_config.weight_config.model_config.num_layers
        == 3
    )
