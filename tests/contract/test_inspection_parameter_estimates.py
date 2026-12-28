from __future__ import annotations

import json
from inspect import Parameter, signature
from unittest.mock import patch

import pytest

from emperor.attention import (
    SelfAttentionConfig,
    SoftMixtureAttentionConfig,
    SparseTopKAttentionConfig,
)
from emperor.augmentations.adaptive_parameters import MatrixWeightsMixtureConfig
from emperor.compression import (
    Compression,
    CompressionConfig,
    CompressionOptions,
    RestorationOptions,
)
from emperor.config import ModelConfig
from emperor.experts import SoftMixtureOfExpertsConfig
from emperor.layers import (
    ActivationOptions,
    LastLayerBiasOptions,
    LayerConfig,
    LayerNormPositionOptions,
    MirroredLayerStackConfig,
)
from emperor.linears import LinearLayerConfig
from model_runtime.inspection import InspectionError, InspectionRequest, inspect_model
from model_runtime.inspection.preflight import preflight_inspection_configuration
from model_runtime.packages import ModelPackage
from models.catalog import discover_model_packages, model_package

_MAXIMUM_DEFAULT_ESTIMATE_TO_ACTUAL_RATIO = 200


@pytest.mark.parametrize(
    "package",
    discover_model_packages(),
    ids=lambda package: package.catalog_key,
)
def test_default_parameter_estimate_is_safe_and_bounded(package) -> None:
    preset = package.default_preset
    estimate = preflight_inspection_configuration(package, {}, preset)
    configuration = package.build_configuration(preset)
    model = package.build_model(configuration)
    actual_parameter_count = sum(parameter.numel() for parameter in model.parameters())

    assert actual_parameter_count <= estimate
    assert (
        estimate <= actual_parameter_count * _MAXIMUM_DEFAULT_ESTIMATE_TO_ACTUAL_RATIO
    )
    assert estimate <= package.inspection_construction_limits.maximum_parameter_estimate


def _dataset(package: ModelPackage, name: str) -> type:
    return next(
        dataset
        for options in package.dataset_metadata.values()
        for dataset in options
        if dataset.__name__ == name
    )


def test_effective_dataset_dimensions_tighten_linear_inspection_preflight() -> None:
    package = model_package("linears/linear")
    assert package is not None
    dataset = _dataset(package, "Cifar100")
    configuration = package.build_configuration(package.default_preset, dataset)

    assert (
        preflight_inspection_configuration(
            package,
            {},
            package.default_preset,
        )
        == 68_416
    )
    assert (
        preflight_inspection_configuration(
            package,
            {},
            package.default_preset,
            effective_configuration=configuration,
        )
        == 144_512
    )


def test_dense_parameter_estimate_for_explicit_small_dimensions() -> None:
    package = model_package("linears/linear")
    assert package is not None
    estimate = preflight_inspection_configuration(
        package,
        {
            "input_dim": 3,
            "hidden_dim": 4,
            "output_dim": 5,
            "stack_num_layers": 1,
            "submodule_stack_hidden_dim": 4,
            "submodule_stack_num_layers": 2,
        },
        package.default_preset,
    )
    # Input/output projections plus six dense matrices per layer.
    assert estimate == 4 * (3 + 5) + 3 * 6 * 4**2


@pytest.mark.parametrize("depth_per_arm", [1, 3])
def test_inspection_budgets_both_arms_of_a_mirrored_compression_model(
    depth_per_arm: int,
) -> None:
    package = model_package("linears/linear")
    assert package is not None
    projection = MirroredLayerStackConfig(
        hidden_dim=31,
        num_layers=depth_per_arm,
        apply_output_postprocessing_flag=False,
        last_layer_bias_option=LastLayerBiasOptions.DEFAULT,
        layer_config=LayerConfig(
            activation=ActivationOptions.GELU,
            dropout_probability=0.0,
            layer_norm_position=LayerNormPositionOptions.DISABLED,
            layer_model_config=LinearLayerConfig(bias_flag=True),
        ),
    )
    overrides = {
        "stack_compression_config": CompressionConfig(
            option=CompressionOptions.TOKEN_MIXER,
            max_slots=7,
            compression_model_config=projection,
        )
    }
    preset = package.default_preset
    configuration = package.build_configuration(preset, config_overrides=overrides)
    baseline = preflight_inspection_configuration(
        package, {}, preset, effective_configuration=package.build_configuration(preset)
    )
    estimate = preflight_inspection_configuration(
        package, overrides, preset, effective_configuration=configuration
    )
    model = package.build_model(configuration)
    compressor_parameters = sum(
        parameter.numel()
        for name, parameter in model.named_parameters()
        if name.startswith("main_model.compressor.")
    )
    assert estimate - baseline == compressor_parameters


@pytest.mark.parametrize(
    "method",
    [
        method
        for method in CompressionOptions
        if method is not CompressionOptions.DYNAMIC_CHUNK
    ],
)
@pytest.mark.parametrize(
    ("slots", "gate", "custom"), [(2, False, False), (2, True, True), (5, True, False)]
)
def test_append_estimate_only_budgets_generated_positions_and_an_active_gate(
    method: CompressionOptions, slots: int, gate: bool, custom: bool
) -> None:
    package = model_package("vit/linear")
    assert package is not None
    preset = package.default_preset
    base = {"image_patch_size": 14}
    plain = package.build_configuration(preset, config_overrides=base)
    assert plain.sequence_length == 5 and plain.hidden_dim is not None
    baseline = preflight_inspection_configuration(
        package, base, preset, effective_configuration=plain
    )
    overrides = {
        **base,
        "stack_compression_config": CompressionConfig(
            max_slots=slots,
            option=method,
            restoration_option=RestorationOptions.PRESERVE_AND_APPEND,
            generator_gate_flag=gate,
            generator_model_config=LinearLayerConfig(bias_flag=False)
            if custom
            else None,
        ),
    }
    configuration = package.build_configuration(preset, config_overrides=overrides)
    estimate = preflight_inspection_configuration(
        package, overrides, preset, effective_configuration=configuration
    )
    width = plain.hidden_dim
    if method is CompressionOptions.TOKEN_MIXER:
        compression = (5 + 1) * slots
    elif method in (
        CompressionOptions.SOFT_SLOT,
        CompressionOptions.SOFT_CLUSTER,
        CompressionOptions.OPTIMAL_TRANSPORT,
    ):
        compression = (width + 1) * slots
    elif method is CompressionOptions.LOCAL_PROJECTION:
        capacity = (5 + slots - 1) // slots
        compression = (capacity * width + 1) * width
    elif method is CompressionOptions.LATENT_RESAMPLER:
        compression = slots * width + 4 * (width + 1) * width
    else:
        compression = 0
    generated = 5 - slots
    expected = compression + (slots + int(not custom)) * generated
    assert estimate - baseline == expected + int(gate and generated > 0)
    model = package.build_model(configuration)
    (compressor,) = [
        module for module in model.modules() if isinstance(module, Compression)
    ]
    assert estimate - baseline == sum(p.numel() for p in compressor.parameters())


def test_variable_chunk_count_cannot_have_a_fixed_suffix() -> None:
    config = CompressionConfig(
        option=CompressionOptions.DYNAMIC_CHUNK,
        max_slots=2,
        sequence_length=5,
        input_dim=8,
        restoration_option=RestorationOptions.PRESERVE_AND_APPEND,
    )
    with pytest.raises(ValueError, match="DYNAMIC_CHUNK"):
        config.build()


def test_inactive_mixed_image_output_bank_does_not_inflate_encoder_estimate():
    package = model_package("linears/linear")
    assert package is not None
    estimate = preflight_inspection_configuration(
        package, {"output_weight_mixture_num_experts": 1}, package.default_preset
    )
    larger_bank = preflight_inspection_configuration(
        package, {"output_weight_mixture_num_experts": 24}, package.default_preset
    )
    assert larger_bank == estimate


def test_disabled_cluster_does_not_change_parameter_estimate() -> None:
    package = model_package("linears/linear")
    assert package is not None
    preset = package.default_preset

    estimate = preflight_inspection_configuration(package, {}, preset)
    with_inactive_router = preflight_inspection_configuration(
        package,
        {"cluster_flag": False, "cluster_terminal_router_num_layers": 8},
        preset,
    )

    assert with_inactive_router == estimate


def test_clustered_vit_estimates_matrix_banks_separately_from_experts() -> None:
    package = model_package("vit/expert_linear_adaptive")
    assert package is not None
    # VIT-012 uses 49 Neurons, separate adaptive attention projections, and
    # 12 feed-forward experts. Its 48-matrix banks are repeated parameters.
    overrides = {
        "adaptive_generator_stack_num_layers": 3,
        "attention_option": SelfAttentionConfig,
        "cluster_flag": True,
        "cluster_x_axis_total_neurons": 7,
        "cluster_y_axis_total_neurons": 7,
        "expert_stack_num_layers": 1,
        "ff_num_layers": 1,
        "num_experts": 12,
        "output_weight_mixture_num_experts": 8,
        "output_weight_mixture_scorer_num_layers": 3,
        "expert_option": SoftMixtureOfExpertsConfig,
        "stack_num_layers": 1,
        "weight_mixture_num_experts": 24,
        "weight_mixture_router_generator_stack_num_layers": 3,
        "weight_option": MatrixWeightsMixtureConfig,
        "weight_option_flag": True,
    }
    estimate = preflight_inspection_configuration(
        package, overrides, package.default_preset
    )
    more_matrices = preflight_inspection_configuration(
        package, {**overrides, "weight_mixture_num_experts": 48}, package.default_preset
    )
    more_experts = preflight_inspection_configuration(
        package, {**overrides, "num_experts": 16}, package.default_preset
    )

    assert more_matrices > estimate
    assert more_experts > estimate
    assert more_matrices <= 268_435_456

    for oversized in (
        {"weight_mixture_num_experts": 1024},
        {"ff_num_layers": 10},
        {
            "attention_option": SparseTopKAttentionConfig,
            "weight_mixture_num_experts": 48,
        },
        {
            "attention_option": SoftMixtureAttentionConfig,
            "weight_mixture_num_experts": 48,
        },
    ):
        with pytest.raises(InspectionError, match="exceeds the Model Package limit"):
            preflight_inspection_configuration(
                package, {**overrides, **oversized}, package.default_preset
            )


def test_effective_configuration_is_an_additive_keyword_only_preflight_input() -> None:
    parameter = signature(preflight_inspection_configuration).parameters[
        "effective_configuration"
    ]

    assert parameter.kind is Parameter.KEYWORD_ONLY
    assert parameter.default is None


def test_effective_root_dimensions_do_not_depend_on_runtime_default_names() -> None:
    package = model_package("transformer/linear")
    assert package is not None
    configuration = ModelConfig(
        input_dim=2_000_000,
        hidden_dim=20_000,
        output_dim=2_000_000,
        sequence_length=64,
    )

    with pytest.raises(
        InspectionError,
        match="field 'INPUT_DIM' value 2000000 exceeds",
    ):
        preflight_inspection_configuration(
            package,
            {},
            package.default_preset,
            effective_configuration=configuration,
        )


@pytest.mark.parametrize(
    ("package_key", "dataset_name", "memory_limit_bytes", "parameter_limit"),
    (
        ("linears/linear", "Cifar100", 1_120_000, 70_000),
        ("gpt/linear", "WikiText103", 160_000_000, 10_000_000),
    ),
)
def test_dataset_effective_preflight_rejects_before_model_allocation(
    package_key: str,
    dataset_name: str,
    memory_limit_bytes: int,
    parameter_limit: int,
) -> None:
    package = model_package(package_key)
    assert package is not None

    with patch.object(
        ModelPackage,
        "build_model",
        side_effect=AssertionError("model constructor was observed"),
    ) as build_model:
        with pytest.raises(
            InspectionError,
            match=(
                rf"estimated parameter count [0-9]+ exceeds the "
                rf"memory-derived maximum of {parameter_limit}\."
            ),
        ):
            inspect_model(
                package,
                InspectionRequest(
                    preset="baseline",
                    dataset=dataset_name,
                    memory_limit_bytes=memory_limit_bytes,
                ),
            )

    build_model.assert_not_called()


@pytest.mark.parametrize(
    ("task", "dataset", "head_prefix"),
    (
        ("masked-image-pretraining", "Cifar10", "reconstruction_head"),
        (
            "mixed-image-classification",
            "MixedImageClassification",
            "mixed_image_head",
        ),
    ),
)
@pytest.mark.parametrize(
    ("field", "value", "error"),
    (
        ("bank_size", 512, "exceeds the memory-derived maximum"),
        (
            "adaptive_config",
            json.dumps(
                {
                    "type": "AdaptiveParameterAugmentationConfig",
                    "weight_config": {
                        "type": "MatrixWeightsMixtureConfig",
                        "num_experts": 100_000,
                    },
                }
            ),
            "Adaptive head field 'num_experts' value 100000 exceeds the Inspection maximum",
        ),
    ),
)
def test_image_task_head_bank_is_budgeted_before_model_allocation(
    task: str, dataset: str, head_prefix: str, field: str, value: int | str, error: str
) -> None:
    package = model_package("linears/linear")
    assert package is not None

    with patch.object(ModelPackage, "build_model") as build_model:
        with pytest.raises(InspectionError, match=error):
            inspect_model(
                package,
                InspectionRequest(
                    preset="baseline",
                    dataset=dataset,
                    experiment_task=task,
                    overrides={
                        f"{head_prefix}_option": "ADAPTIVE_LINEAR",
                        f"{head_prefix}_{field}": value,
                    },
                    memory_limit_bytes=16_000_000,
                ),
            )

    build_model.assert_not_called()


@pytest.mark.parametrize(
    "package_key",
    ("vit/expert_linear", "vit/expert_linear_adaptive"),
)
def test_effective_configuration_cannot_lower_existing_admission_estimate(
    package_key: str,
) -> None:
    package = model_package(package_key)
    assert package is not None
    raw_estimate = preflight_inspection_configuration(
        package,
        {},
        package.default_preset,
    )
    configuration = package.build_configuration(package.default_preset)
    effective_estimate = preflight_inspection_configuration(
        package,
        {},
        package.default_preset,
        effective_configuration=configuration,
    )
    model = package.build_model(configuration)
    actual_parameter_count = sum(parameter.numel() for parameter in model.parameters())

    assert effective_estimate == raw_estimate
    assert actual_parameter_count <= effective_estimate


def test_every_catalog_dataset_configuration_passes_production_preflight() -> None:
    for package in discover_model_packages():
        for datasets in package.dataset_metadata.values():
            for dataset in datasets:
                admitted = []
                for preset in package.preset_type:
                    try:
                        package.validate_run_dataset(
                            package.preset_name(preset), dataset, {}
                        )
                    except ValueError:
                        continue
                    admitted.append(preset)
                    configuration = package.build_configuration(preset, dataset)
                    estimate = preflight_inspection_configuration(
                        package,
                        {},
                        preset,
                        effective_configuration=configuration,
                        memory_limit_bytes=4 * 1024**3,
                    )
                    assert estimate > 0, (package.catalog_key, preset, dataset.__name__)
                assert admitted, (package.catalog_key, dataset.__name__)
