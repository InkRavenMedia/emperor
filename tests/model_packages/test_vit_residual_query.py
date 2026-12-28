from importlib import import_module

import pytest
import torch

from emperor.augmentations.adaptive_parameters import (
    AdaptiveLinearLayerConfig,
    LinearDecayConfig,
    LowRankDynamicWeightConfig,
    MatrixBiasMixtureConfig,
    MatrixWeightsMixtureConfig,
    MeanGroupingConfig,
    StandardDynamicDiagonalConfig,
    TopSliceAxisMaskConfig,
)
from emperor.datasets.image.classification import Cifar10
from emperor.layers import (
    ActivationOptions,
    AttentionResidualConfig,
    LayerNormPositionOptions,
    LayerStackConfig,
    NormalizationOptions,
    RecurrentLayerConfig,
    WeightedResidualConfig,
)
from emperor.linears import LinearLayerConfig
from model_runtime.inspection import configuration_schema
from models._projection_model import ProjectionModelOptions
from models.catalog import discover_model_packages
from tests.model_packages.test_attention_residual_options import walk
from tests.model_packages.test_recurrent_runtime_control_scope import (
    _config_builder_type,
)
from tests.model_packages.test_soft_moe_cli import cli_values

VIT_PACKAGES = tuple(
    package
    for package in discover_model_packages()
    if package.identity.model_type == "vit"
)


@pytest.fixture(params=VIT_PACKAGES, ids=lambda package: package.catalog_key)
def package(request):
    return request.param


RECURRENT = dict(
    recurrent_flag=True,
    recurrent_residual_connection_option=AttentionResidualConfig,
    recurrent_residual_model_flag=True,
    recurrent_residual_block_size=1,
    recurrent_residual_rms_norm_epsilon=1e-6,
)


def build_encoder(package, **updates):
    cfg = package.build_configuration(config_overrides=RECURRENT | updates)
    return next(
        item
        for item in walk(cfg.experiment_config)
        if isinstance(item, RecurrentLayerConfig)
    )


@pytest.mark.parametrize(
    "modeled,shared", [(False, False), (True, False), (True, True)]
)
def test_vit_residual_sharing_is_opt_in(package, modeled, shared):
    cfg = build_encoder(
        package,
        recurrent_residual_model_flag=modeled,
        recurrent_residual_share_model_flag=shared,
    )
    residual = cfg.residual_config
    assert isinstance(residual.model_config, LayerStackConfig) is modeled
    assert bool(residual.share_model_flag) is shared
    assert not build_encoder(package).residual_config.share_model_flag
    pipeline = cfg.build().pipeline
    primary = pipeline.residual.connection
    second = pipeline.residual_schedule.connection_for_transition(primary, 1)
    assert (second is primary) is shared


@pytest.mark.parametrize(
    "updates",
    [
        {"recurrent_flag": False},
        {"recurrent_residual_model_flag": False},
        {"recurrent_residual_connection_option": WeightedResidualConfig},
        {"recurrent_residual_connection_option": None},
    ],
)
def test_sharing_requires_a_recurrent_attention_query_model(package, updates):
    with pytest.raises(
        ValueError, match="recurrent_residual_share_model_flag requires"
    ):
        build_encoder(package, recurrent_residual_share_model_flag=True, **updates)


def test_weighted_scorer_requires_adaptive_query(package):
    with pytest.raises(ValueError, match="ADAPTIVE_LINEAR"):
        build_encoder(
            package,
            residual_query_adaptive_generator_stack_weighted_residual_flag=True,
        )


def test_vit_query_controls_match_across_packages():
    def fields(package):
        return {
            field.key: field
            for field in configuration_schema(package).fields
            if field.key.startswith(("RESIDUAL_QUERY_", "RECURRENT_RESIDUAL_"))
        }

    reference = fields(
        next(p for p in VIT_PACKAGES if p.catalog_key == "vit/expert_linear_adaptive")
    )
    for package in VIT_PACKAGES:
        assert fields(package) == reference, package.catalog_key


def test_share_flag_in_cli_and_inspection(package):
    schema = {field.key: field for field in configuration_schema(package).fields}
    field = schema["RECURRENT_RESIDUAL_SHARE_MODEL_FLAG"]
    assert field.value_type == "bool"
    assert field.default is False
    assert "RMSNorm" in field.description
    assert {rule.key for rule in field.applicable_when} == {
        "RECURRENT_FLAG",
        "RECURRENT_RESIDUAL_CONNECTION_OPTION",
        "RECURRENT_RESIDUAL_MODEL_FLAG",
    }
    values = cli_values(package, ["--recurrent-residual-share-model-flag", "true"])
    assert build_encoder(package, **values).residual_config.share_model_flag is True


def test_linear_projection_preserves_the_existing_stack_when_omitted(package):
    options = dict(
        residual_stack_independent_flag=True,
        residual_stack_bias_flag=False,
        residual_stack_hidden_dim=19,
        residual_stack_num_layers=3,
        residual_stack_activation=ActivationOptions.TANH,
    )
    plain = build_encoder(
        package, **options, residual_query_model_option=ProjectionModelOptions.LINEAR
    ).residual_config.model_config
    assert type(plain) is LinearLayerConfig
    assert plain.bias_flag is False
    stack = build_encoder(
        package,
        **options,
        residual_query_model_option=ProjectionModelOptions.LINEAR_STACK,
    ).residual_config.model_config
    assert stack == build_encoder(package, **options).residual_config.model_config
    assert (stack.num_layers, stack.hidden_dim) == (3, 19)
    assert stack.layer_config.activation is ActivationOptions.TANH


def test_projection_requires_a_supported_generated_query(package):
    with pytest.raises(ValueError, match="residual_query_model_option requires"):
        build_encoder(
            package,
            recurrent_residual_model_flag=False,
            residual_query_model_option=ProjectionModelOptions.LINEAR,
        )
    with pytest.raises(ValueError, match="RECURRENT_LINEAR"):
        build_encoder(
            package, residual_query_model_option=ProjectionModelOptions.RECURRENT_LINEAR
        )


@pytest.mark.parametrize("depth", [1, 2])
def test_adaptive_query_and_generator_depths_are_independent(package, depth):
    encoder = build_encoder(
        package,
        residual_stack_independent_flag=True,
        residual_stack_num_layers=depth,
        residual_stack_hidden_dim=24,
        residual_query_model_option=ProjectionModelOptions.ADAPTIVE_LINEAR,
        residual_query_adaptive_generator_stack_hidden_dim=13,
        residual_query_adaptive_generator_stack_num_layers=3,
        residual_query_adaptive_generator_stack_activation=ActivationOptions.TANH,
        residual_query_weight_mixture_num_experts=5,
    )
    stack = encoder.residual_config.model_config
    assert (stack.num_layers, stack.hidden_dim) == (depth, 24)
    projection = stack.layer_config.layer_model_config
    assert isinstance(projection, AdaptiveLinearLayerConfig)
    augmentation = projection.adaptive_augmentation_config
    assert isinstance(augmentation.weight_config, MatrixWeightsMixtureConfig)
    assert augmentation.weight_config.num_experts == 5
    generator = augmentation.model_config
    assert (generator.num_layers, generator.hidden_dim) == (3, 13)
    assert generator.layer_config.activation is ActivationOptions.TANH
    assert generator.layer_config.residual_config is None
    model = encoder.build()
    query = model.pipeline.residual.connection.query_model
    assert len(query) == depth
    for layer in query:
        assert layer.model.adaptive_behaviour is not None


def test_query_scorer_weighted_residuals_are_opt_in_and_skip_the_readout(package):
    key = "RESIDUAL_QUERY_ADAPTIVE_GENERATOR_STACK_WEIGHTED_RESIDUAL_FLAG"
    field = next(f for f in configuration_schema(package).fields if f.key == key)
    assert field.default is False
    assert field.value_type == "bool"
    assert "sigmoid" in field.description
    values = cli_values(
        package,
        [
            "--residual-query-model-option",
            "ADAPTIVE_LINEAR",
            "--residual-query-adaptive-generator-stack-weighted-residual-flag",
            "true",
            "--residual-query-adaptive-generator-stack-num-layers",
            "5",
            "--residual-query-adaptive-generator-stack-layer-norm-position",
            "BEFORE",
            "--residual-query-adaptive-generator-stack-last-layer-bias-option",
            "DISABLED",
            "--residual-query-weight-mixture-num-experts",
            "12",
        ],
    )
    encoder = build_encoder(
        package,
        hidden_dim=32,
        recurrent_residual_share_model_flag=True,
        residual_stack_independent_flag=True,
        residual_stack_num_layers=1,
        **values,
    )
    query = encoder.build().pipeline.residual.connection.query_model
    bank = query[0].model.adaptive_behaviour.weight_model
    assert bank.parameter_bank.shape == (12, 32, 32)
    scorer = bank.model
    assert len(scorer) == 5
    residual = scorer.cfg.layer_config.residual_config
    assert isinstance(residual, WeightedResidualConfig)
    assert residual.model_config is None
    assert residual.coefficient_activation is ActivationOptions.SIGMOID
    weights = [layer.pipeline.residual.connection.raw_weight for layer in scorer[:4]]
    assert len({id(weight) for weight in weights}) == 4
    assert all(weight.numel() == 1 for weight in weights)
    assert scorer[-1].cfg.residual_config is None
    assert scorer[-1].model.bias_params is None
    scores = scorer.forward_hidden(torch.randn(2, 5, 32))
    assert scores.shape == (2, 5, 12)
    scores.square().mean().backward()
    assert all(torch.isfinite(weight.grad).all() for weight in weights)


def test_query_cli_and_inspection_build_independent_adaptive_projections(package):
    schema = {field.key: field for field in configuration_schema(package).fields}
    assert set(schema["RESIDUAL_QUERY_MODEL_OPTION"].choices) == {
        "LINEAR",
        "LINEAR_STACK",
        "ADAPTIVE_LINEAR",
    }
    assert schema["RESIDUAL_QUERY_MODEL_CONFIG"].value_type == "json"
    for key in package.runtime_defaults_spec.supported_keys:
        if key.startswith("RESIDUAL_QUERY_") and not key.startswith(
            ("RESIDUAL_QUERY_MODEL_", "RESIDUAL_QUERY_STACK_")
        ):
            assert any(
                condition.key == "RESIDUAL_QUERY_MODEL_OPTION"
                and condition.values == ("ADAPTIVE_LINEAR",)
                for condition in schema[key].applicable_when
            ), key
    assert (
        "MatrixWeightsMixtureConfig" in schema["RESIDUAL_QUERY_WEIGHT_OPTION"].choices
    )
    assert "MeanGroupingConfig" in schema["RESIDUAL_QUERY_GROUPING_METHOD"].choices
    values = cli_values(
        package,
        [
            "--residual-query-model-option",
            "ADAPTIVE_LINEAR",
            "--residual-query-weight-option",
            "MatrixWeightsMixtureConfig",
            "--residual-query-weight-mixture-num-experts",
            "7",
            "--residual-query-adaptive-generator-stack-hidden-dim",
            "11",
            "--residual-query-grouping-method",
            "MeanGroupingConfig",
            "--residual-query-grouping-scope",
            "SEQUENCE",
            "--residual-query-grouping-input-order",
            "BATCH_FIRST",
            "--residual-query-grouping-sequence-length",
            "101",
            "--residual-query-group-count",
            "1",
        ],
    )
    settings = dict(
        weight_option_flag=True,
        weight_option=MatrixWeightsMixtureConfig,
        weight_mixture_num_experts=3,
        adaptive_generator_stack_hidden_dim=17,
    )
    if "WEIGHT_OPTION_FLAG" not in package.runtime_defaults_spec.supported_keys:
        settings = {}
    cfg = build_encoder(package, **settings, **values)
    assert cfg.block_config == build_encoder(package, **settings).block_config
    query = cfg.residual_config.model_config.layer_config.layer_model_config
    augmentation = query.adaptive_augmentation_config
    assert augmentation.weight_config.num_experts == 7
    assert augmentation.model_config.hidden_dim == 11
    assert isinstance(augmentation.grouping_config, MeanGroupingConfig)
    assert augmentation.grouping_config.sequence_length == 101


def test_adaptive_settings_reach_the_query_layers_and_backward_pass(package):
    encoder = build_encoder(
        package,
        recurrent_residual_share_model_flag=True,
        residual_query_model_option=ProjectionModelOptions.ADAPTIVE_LINEAR,
        residual_query_weight_option=LowRankDynamicWeightConfig,
        residual_query_generator_depth=2,
        residual_query_weight_decay_option=LinearDecayConfig,
        residual_query_weight_decay_rate=0.1,
        residual_query_weight_decay_warmup_batches=7,
        residual_query_bias_option_flag=True,
        residual_query_bias_option=MatrixBiasMixtureConfig,
        residual_query_bias_mixture_num_experts=3,
        residual_query_diagonal_option_flag=True,
        residual_query_diagonal_option=StandardDynamicDiagonalConfig,
        residual_query_mask_option_flag=True,
        residual_query_row_mask_option=TopSliceAxisMaskConfig,
        residual_query_mask_floor=0.05,
        residual_query_adaptive_generator_stack_bias_flag=False,
        residual_query_adaptive_generator_stack_normalization=NormalizationOptions.LAYER_NORM,
        residual_query_adaptive_generator_stack_layer_norm_position=LayerNormPositionOptions.BEFORE,
    )
    stack = encoder.residual_config.model_config
    aug = stack.layer_config.layer_model_config.adaptive_augmentation_config
    assert aug.weight_config.generator_depth == 2
    assert aug.weight_config.decay_config == LinearDecayConfig(0.1, 7)
    assert aug.bias_config.num_experts == 3
    assert isinstance(aug.diagonal_config, StandardDynamicDiagonalConfig)
    assert aug.mask_config.mask_floor == 0.05
    generator = aug.model_config.layer_config
    assert generator.layer_model_config.bias_flag is False
    assert generator.normalization is NormalizationOptions.LAYER_NORM
    assert generator.layer_norm_position is LayerNormPositionOptions.BEFORE
    connection = encoder.build().pipeline.residual.connection
    current = torch.randn(2, 5, encoder.output_dim, requires_grad=True)
    initial = torch.randn_like(current)
    output = connection(current, initial, connection.new_state(initial))
    output.square().mean().backward()
    assert torch.isfinite(current.grad).all()
    assert current.grad.abs().sum() > 0


def test_adaptive_query_requires_an_active_adaptive_parameter(package):
    with pytest.raises(ValueError, match="at least one adaptive"):
        build_encoder(
            package,
            residual_query_model_option=ProjectionModelOptions.ADAPTIVE_LINEAR,
            residual_query_weight_option_flag=False,
        )


@pytest.mark.parametrize("projection", [None, ProjectionModelOptions.ADAPTIVE_LINEAR])
def test_query_package_defaults_work_without_flat_overrides(
    package, monkeypatch, projection
):
    module = f"models.vit.{package.identity.model}"
    config = import_module(module + ".config")
    runtime_from_flat = import_module(module + ".runtime_defaults").runtime_from_flat
    builder = _config_builder_type(package.catalog_key)
    settings = RECURRENT | dict(
        recurrent_residual_share_model_flag=True,
        residual_query_model_option=projection,
        residual_query_weight_mixture_num_experts=6,
    )
    for key, value in settings.items():
        monkeypatch.setattr(config, key.upper(), value)
    cfg = builder(runtime=runtime_from_flat()).build()
    encoder = next(
        item
        for item in walk(cfg.experiment_config)
        if isinstance(item, RecurrentLayerConfig)
    )
    assert encoder.residual_config.share_model_flag
    linear = encoder.residual_config.model_config.layer_config.layer_model_config
    if projection is None:
        assert type(linear) is LinearLayerConfig
    else:
        assert linear.adaptive_augmentation_config.weight_config.num_experts == 6


@pytest.mark.parametrize("weighted", [False, True], ids=["grouped", "weighted"])
def test_compressed_vit_reuses_one_generator_after_each_token_restoration(
    package, weighted
):
    settings = RECURRENT | dict(
        batch_size=4,
        hidden_dim=32,
        image_patch_size=5,
        image_patch_stride=3,
        stack_num_layers=1,
        recurrent_initial_iterations=4,
        recurrent_max_steps=4,
        recurrent_no_gradient_transition_count=0,
        recurrent_compression_slots=12,
        recurrent_residual_share_model_flag=True,
        residual_stack_independent_flag=True,
        residual_stack_hidden_dim=32,
        residual_query_model_option="ADAPTIVE_LINEAR",
    )
    if weighted:
        settings.update(
            recurrent_compression_option="TOKEN_MIXER",
            recurrent_compression_slots=32,
            residual_stack_num_layers=1,
            residual_stack_bias_flag=False,
            residual_stack_last_layer_bias_option="DISABLED",
            residual_stack_apply_output_postprocessing_flag=False,
            residual_query_weight_mixture_num_experts=12,
            residual_query_adaptive_generator_stack_num_layers=5,
            residual_query_adaptive_generator_stack_layer_norm_position="BEFORE",
            residual_query_adaptive_generator_stack_last_layer_bias_option="DISABLED",
            residual_query_adaptive_generator_stack_weighted_residual_flag=True,
        )
    else:
        settings.update(
            residual_stack_num_layers=2,
            residual_query_adaptive_generator_stack_hidden_dim=16,
            residual_query_grouping_method="MeanGroupingConfig",
            residual_query_grouping_scope="SEQUENCE",
            residual_query_grouping_sequence_length=101,
            residual_query_grouping_input_order="BATCH_FIRST",
            residual_query_group_count=1,
        )
    if package.identity.model.startswith("expert_"):
        settings.update(num_experts=4, top_k=2)
    if package.identity.model == "expert_linear_adaptive":
        settings["attention_option"] = "SelfAttentionConfig"
    cfg = package.build_configuration(
        dataset=Cifar10,
        config_overrides=package.runtime_defaults_spec.parse_overrides(settings),
    )
    model = package.build_model(cfg).eval()
    residual = model.transformer.pipeline.residual.connection
    if weighted:
        bank = residual.query_model[0].model.adaptive_behaviour.weight_model
        assert bank.parameter_bank.shape == (12, 32, 32)
        assert sum(p.numel() for p in bank.model.parameters()) == 4740
    restored = []
    queries = []

    def capture_restoration(module, inputs, output):
        restored.append(output.hidden.detach())

    def check_restored_tokens(module, inputs):
        torch.testing.assert_close(inputs[0].hidden, restored[-1], rtol=0, atol=0)

    def capture_query(module, inputs, output):
        assert output.hidden.shape == (4, 101, 32)
        output.hidden.retain_grad()
        queries.append(output.hidden)

    with (
        model.transformer.step.compressor.register_forward_hook(capture_restoration),
        residual.query_model.register_forward_pre_hook(check_restored_tokens),
        residual.query_model.register_forward_hook(capture_query),
    ):
        result = model(torch.randn(4, 3, 32, 32))
    logits = result[0] if isinstance(result, tuple) else result
    assert logits.shape == (4, 10)
    assert torch.isfinite(logits).all()
    assert len(queries) == len(restored) == 4
    logits.square().mean().backward()
    for tensor in [*queries, *residual.parameters()]:
        assert torch.isfinite(tensor.grad).all()
        assert tensor.grad.abs().sum() > 0
