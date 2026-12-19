"""Public compression controls on the hidden stages of Model Packages."""

import pytest
import torch

from models.catalog import discover_model_packages, model_package
from tests.model_packages.test_soft_moe_cli import cli_values


@pytest.mark.parametrize("name", ["linears/linear", "linears/linear_adaptive"])
def test_hidden_feature_compression_cli_preserves_classifier_boundaries(name):
    package = model_package(name)
    values = cli_values(
        package,
        [
            "--hidden-dim",
            "16",
            "--stack-num-layers",
            "3",
            "--stack-compression-slots",
            "8",
            "--stack-compression-option",
            "TOKEN_MIXER",
            "--layer-compression-slots",
            "4",
            "--layer-compression-option",
            "SOFT_SLOT",
        ],
    )
    config = package.build_configuration(config_overrides=values)
    model = package.build_model(config)
    assert model.input_model.output_dim == model.output_model.input_dim == 16
    assert model.main_model.compressor.max_slots == 8
    for layer in model.main_model:
        assert layer.input_dim == 8
        assert layer.model.input_dim == layer.model.output_dim == 4
    result = model(torch.randn(2, 1, 28, 28))
    logits = result[0] if isinstance(result, tuple) else result
    assert logits.shape == (2, 10)
    logits.sum().backward()
    assert all(p.grad is not None for p in model.main_model.compressor.parameters())


def _reference(**settings):
    import json
    from pathlib import Path

    from model_runtime.inspection import InspectionRequest
    from model_runtime.inspection.materialization import materialize_configuration

    path = Path(__file__).parent / "fixtures/vit_019_runtime_overrides.json"
    request = InspectionRequest(
        preset="baseline",
        dataset="mixed-image-pretraining-extended",
        experiment_task="image-classification-reconstruction",
        overrides=json.loads(path.read_text()) | settings,
    )
    return materialize_configuration(
        model_package("vit/expert_linear_adaptive"), request
    ).configuration


def _reference_neuron(outer, inner, *, share=False):
    from dataclasses import replace

    config = _reference(
        cluster_nucleus_compression_option=outer,
        recurrent_compression_option=inner,
        cluster_nucleus_compression_share_parameters_flag=share,
        recurrent_compression_share_parameters_flag=share,
    )
    cluster = config.experiment_config.encoder_config
    assert config.sequence_length == 101 and cluster.learning_config is None
    assert cluster.max_steps == 7 and config.objective.value == "both"
    assert (
        cluster.initial_x_axis_total_neurons
        == cluster.initial_y_axis_total_neurons
        == 3
    )
    template = cluster.neuron_config
    terminal = replace(
        template.terminal_config,
        x_axis_position=1,
        y_axis_position=1,
        z_axis_position=1,
    )
    return replace(template, terminal_config=terminal).build().eval()


@pytest.mark.parametrize("outer", ["SOFT_SLOT", "TOKEN_MIXER"])
@pytest.mark.parametrize("inner", ["SOFT_SLOT", "TOKEN_MIXER"])
def test_reference_neuron_round_trip(outer, inner):
    from emperor.transformer import TransformerEncoderLayerState

    neuron = _reference_neuron(outer, inner)
    recurrent = neuron.nucleus.model
    lengths = []
    hooks = [
        block.register_forward_pre_hook(
            lambda module, args: lengths.append(args[0].hidden.size(-2))
        )
        for block in (neuron.nucleus, recurrent.step.block_model)
    ]
    images = torch.randn(2, 101, 32, requires_grad=True)
    state = neuron(TransformerEncoderLayerState(hidden=images))
    for hook in hooks:
        hook.remove()
    assert lengths == [32] + [12] * 6
    assert state.hidden.shape == images.shape
    objective = state.hidden.square().mean()
    if state.loss is not None:
        objective = objective + state.loss.sum()
    objective.backward()
    assert torch.isfinite(images.grad).all()
    for module, method in (
        (neuron.sequence_compressor, outer),
        (recurrent.step.compressor, inner),
    ):
        assert module.option.name == method
        banks = [
            p for k, p in module.named_parameters() if k.endswith("parameter_bank")
        ]
        assert len(banks) == (4 if method == "TOKEN_MIXER" else 1)
        assert all(
            p.shape[0] == 32 and p.grad is not None and torch.isfinite(p.grad).all()
            for p in banks
        )


def test_inspection_reports_both_directions_and_their_construction_cost():
    from model_runtime.inspection.model_graph import inspect_model_graph
    from model_runtime.inspection.preflight import preflight_inspection_configuration

    package = model_package("linears/linear")
    preset = package.resolve_preset("baseline")
    options = package.runtime_defaults_spec.parse_overrides(
        {
            "stack_compression_slots": 12,
            "stack_compression_option": "TOKEN_MIXER",
        }
    )
    config = package.build_configuration(config_overrides=options)
    plain = preflight_inspection_configuration(
        package, {}, preset, effective_configuration=package.build_configuration()
    )
    compressed = preflight_inspection_configuration(
        package, options, preset, effective_configuration=config
    )
    assert compressed >= plain + 2 * config.hidden_dim * 12
    graph = inspect_model_graph(package.build_model(config))
    nodes = {node.path: node for node in graph.nodes}
    owner = nodes["main_model.compressor"]
    assert owner.details["compression_method"] == "TOKEN_MIXER"
    assert owner.details["compression_axis"] == "FEATURE"
    assert owner.details["max_slots"] == 12
    assert "main_model.compressor.compression_model" in nodes
    assert "main_model.compressor.decompression_model" in nodes


def _cluster_model(**overrides):
    package = model_package("vit/linear")
    values = package.runtime_defaults_spec.parse_overrides(
        {
            "image_patch_size": 14,
            "stack_num_layers": 1,
            "cluster_flag": True,
            "cluster_nucleus_compression_flag": True,
            "cluster_nucleus_compression_slots": 4,
            "recurrent_flag": True,
            "recurrent_compression_slots": 3,
        }
        | overrides
    )
    return package.build_model(package.build_configuration(config_overrides=values))


def test_default_and_explicit_softslot_preserve_paths_parameters_and_rng():
    torch.manual_seed(19)
    baseline = _cluster_model().eval()
    checkpoint = baseline.state_dict()
    following = torch.rand(3)
    assert any("sequence_compressor.scorer.weight_params" in key for key in checkpoint)
    assert any(
        "nucleus.model.step.compressor.scorer.weight_params" in key
        for key in checkpoint
    )
    torch.manual_seed(19)
    explicit = _cluster_model(
        cluster_nucleus_compression_option="SOFT_SLOT",
        recurrent_compression_option="SOFT_SLOT",
    ).eval()
    torch.testing.assert_close(torch.rand(3), following, rtol=0, atol=0)
    torch.testing.assert_close(explicit.state_dict(), checkpoint, rtol=0, atol=0)
    explicit.load_state_dict(checkpoint, strict=True)
    inputs = torch.randn(2, 1, 28, 28)
    torch.testing.assert_close(baseline(inputs), explicit(inputs), rtol=0, atol=0)
    with pytest.raises(RuntimeError, match="Missing key"):
        _cluster_model(recurrent_compression_option="TOKEN_MIXER").load_state_dict(
            checkpoint, strict=True
        )


def test_growing_neuron_owns_four_nested_compressors_and_syncs_optimizer():
    from types import SimpleNamespace

    from emperor.neuron import NeuronClusterOptimizerSyncCallback

    model = _cluster_model(
        cluster_routing_mode="LEARNED",
        cluster_x_axis_total_neurons=2,
        cluster_initial_x_axis_total_neurons=1,
        cluster_growth_threshold=1,
        cluster_terminal_top_k=2,
        cluster_nucleus_compression_option="TOKEN_MIXER",
        recurrent_compression_option="TOKEN_MIXER",
        stack_compression_slots=2,
        stack_compression_option="TOKEN_MIXER",
        layer_compression_slots=1,
        layer_compression_option="TOKEN_MIXER",
    )
    optimizer = model.configure_optimizers()
    cluster = model.transformer
    previous = set(cluster.cluster)
    model(torch.randn(2, 1, 28, 28))
    (grown,) = set(cluster.cluster) - previous
    neuron = cluster.cluster[grown]
    transition = neuron.nucleus.model.step
    stack = transition.block_model
    compressors = [
        neuron.sequence_compressor,
        transition.compressor,
        stack.compressor,
        stack[0].compressor,
    ]
    assert [c.cfg.sequence_length for c in compressors] == [5, 4, 3, 2]
    params = {id(p) for c in compressors for p in c.parameters()}
    assert params.isdisjoint(id(p) for g in optimizer.param_groups for p in g["params"])
    NeuronClusterOptimizerSyncCallback().sync_optimizers(
        SimpleNamespace(optimizers=[optimizer]), model
    )
    assert params <= {id(p) for g in optimizer.param_groups for p in g["params"]}


@pytest.mark.parametrize("name", ["vit/linear", "mlp_mixer/linear"])
@pytest.mark.parametrize("outer_slots", [None, 4, 1000])
def test_effective_recurrent_length_with_disabled_or_capped_outer_stage(
    name, outer_slots
):
    package = model_package(name)
    options = package.runtime_defaults_spec.parse_overrides(
        {
            "cluster_flag": True,
            "cluster_nucleus_compression_flag": outer_slots is not None,
            "cluster_nucleus_compression_slots": outer_slots or 32,
            "recurrent_flag": True,
            "recurrent_compression_slots": 2,
            "recurrent_compression_option": "TOKEN_MIXER",
        }
    )
    config = package.build_configuration(config_overrides=options)
    neuron = config.experiment_config.encoder_config.neuron_config
    recurrent = neuron.nucleus_config.model_config
    assert recurrent.compression_config.sequence_length == min(
        outer_slots or config.sequence_length, config.sequence_length
    )


@pytest.mark.parametrize("name", ["bert/linear", "gpt/linear", "transformer/linear"])
def test_text_packages_reject_fixed_token_maps(name):
    package = model_package(name)
    settings = package.runtime_defaults_spec.parse_overrides(
        {"layer_compression_slots": 4, "layer_compression_option": "TOKEN_MIXER"}
    )
    with pytest.raises(ValueError, match="fixed-length image"):
        package.build_configuration(config_overrides=settings)


def test_advanced_template_round_trip_and_disabled_selectors():
    from emperor.compression import (
        CompressionAxisOptions,
        CompressionConfig,
        CompressionOptions,
    )
    from emperor.linears import LinearLayerConfig
    from model_runtime.packages.configuration import serialize_config_value

    package = model_package("linears/linear")
    settings = CompressionConfig(
        axis=CompressionAxisOptions.FEATURE,
        max_slots=7,
        option=CompressionOptions.TOKEN_MIXER,
        compression_model_config=LinearLayerConfig(bias_flag=False),
        decompression_model_config=LinearLayerConfig(bias_flag=True),
    )
    values = cli_values(
        package,
        [
            "--stack-compression-config",
            serialize_config_value(settings),
            "--layer-compression-option",
            "TOKEN_MIXER",
        ],
    )
    config = package.build_configuration(config_overrides=values)
    block = config.experiment_config.model_config
    assert (
        block.compression_config == settings
        and block.layer_config.compression_config is None
    )
    compressor = package.build_model(config).main_model.compressor
    assert compressor.compression_model.bias_params is None
    assert compressor.decompression_model.bias_params is not None


def test_inspection_traces_shared_compression_forward_with_physical_width():
    from model_runtime.inspection import InspectionRequest, inspect_model_shapes

    _, trace = inspect_model_shapes(
        model_package("linears/linear"),
        InspectionRequest(
            preset="baseline",
            overrides={
                "stack_compression_slots": 8,
                "stack_compression_option": "TOKEN_MIXER",
            },
        ),
        detail="variables",
    )
    methods = [m for m in trace.methods if m.module_path == "main_model.compressor"]
    assert any(m.qualified_name == "Compression.forward" for m in methods)
    assert any(
        t.shape == (1, 8) for m in methods for v in m.variables for t in v.tensors
    )


@pytest.mark.parametrize("name", ["vit/linear", "mlp_mixer/linear"])
def test_explicit_compression_lengths_are_checked_in_execution_order(name):
    from emperor.compression import CompressionConfig, CompressionOptions
    from emperor.layers import RecurrentCompressionConfig

    package = model_package(name)
    options = dict(
        cluster_flag=True,
        cluster_nucleus_compression_flag=True,
        cluster_nucleus_compression_config=CompressionConfig(max_slots=4),
        recurrent_flag=True,
        recurrent_compression_config=RecurrentCompressionConfig(
            max_slots=2, sequence_length=4, option=CompressionOptions.TOKEN_MIXER
        ),
    )
    config = package.build_configuration(config_overrides=options)
    neuron = config.experiment_config.encoder_config.neuron_config
    assert neuron.sequence_compression_config.max_slots == 4
    assert neuron.nucleus_config.model_config.compression_config.sequence_length == 4
    with pytest.raises(ValueError, match="conflicts"):
        package.build_configuration(
            config_overrides=options | {"cluster_nucleus_compression_slots": 5}
        )
    options["recurrent_compression_config"].sequence_length = config.sequence_length
    with pytest.raises(ValueError, match="must match 4"):
        package.build_configuration(config_overrides=options)


def test_masked_word_mixer_keeps_softslot_and_rejects_fixed_maps():
    from tests.model_packages.test_mlp_mixer_masked_words import configuration

    options = dict(stack_compression_slots=7, layer_compression_slots=3)
    block = configuration(**options).experiment_config.encoder_config.block_config
    assert block.compression_config.max_slots == 7
    assert block.layer_config.compression_config.max_slots == 3
    with pytest.raises(ValueError, match="fixed-length image"):
        configuration(**options, layer_compression_option="TOKEN_MIXER")


def test_shared_reference_runs_both_readouts_with_masked_pixels():
    from emperor.nn import ForwardSchedule

    package = model_package("vit/expert_linear_adaptive")
    config = _reference(
        cluster_nucleus_compression_share_parameters_flag=True,
        recurrent_compression_share_parameters_flag=True,
    )
    network = package.build_model(config).network.eval()
    images = torch.randn(1, 3, 32, 32)
    assert len(network.encoder.transformer.cluster) == 9
    with torch.no_grad(), ForwardSchedule.freeze():
        mask = network.spatial_mask(images, deterministic=True)
        assert mask.any() and not mask.all()
        logits, rgb, auxiliary = network(images, mask=mask)
    assert logits.shape == (1, 1140)
    assert rgb.shape == images.shape
    assert all(t.isfinite().all() for t in (logits, rgb, auxiliary))


def test_recurrent_flat_slot_override_retains_precedence():
    from emperor.layers import RecurrentCompressionConfig

    package = model_package("vit/linear")
    template = RecurrentCompressionConfig(max_slots=8)
    config = package.build_configuration(
        config_overrides={
            "recurrent_flag": True,
            "recurrent_compression_config": template,
            "recurrent_compression_slots": 3,
        }
    )
    assert config.experiment_config.encoder_config.compression_config.max_slots == 3
    assert template.max_slots == 8


@pytest.mark.parametrize(
    "package", discover_model_packages(), ids=lambda p: p.catalog_key
)
def test_package_layer_and_stack_controls_reach_execution(package):
    from emperor.compression import Compression
    from tests.model_packages.test_attention_residual_options import (
        small_overrides,
        synthetic_input,
        tensors,
    )

    family = package.identity.model_type
    text = family in {"bert", "gpt", "transformer"}
    axis = "FEATURE" if family in {"linears", "parametric", "experts"} else "SEQUENCE"
    _, options = small_overrides(package)
    for method in ("SOFT_SLOT", "TOKEN_MIXER"):
        settings = package.runtime_defaults_spec.parse_overrides(
            {
                "layer_compression_option": method,
                "stack_compression_option": method,
                "stack_compression_slots": 3,
                "layer_compression_slots": 2,
            }
        )
        if text and method == "TOKEN_MIXER":
            with pytest.raises(ValueError, match="fixed-length image"):
                package.build_configuration(config_overrides=options | settings)
            continue
        model = package.build_model(
            package.build_configuration(config_overrides=options | settings)
        ).eval()
        owners = [c for c in model.modules() if isinstance(c, Compression)]
        assert {c.max_slots for c in owners} == {2, 3}
        assert all(c.option.name == method and c.axis.name == axis for c in owners)
        with torch.no_grad():
            output = tensors(model(*synthetic_input(package)))[0]
        assert output.shape[0] == 2 and output.isfinite().all()


@pytest.mark.parametrize("inner, share", [("SOFT_SLOT", False), ("TOKEN_MIXER", True)])
def test_reference_neuron_isolates_packed_images(inner, share):
    from emperor.nn import ForwardSchedule
    from emperor.transformer import TransformerEncoderLayerState

    torch.manual_seed(321)
    # Double precision separates reduction-order rounding from cross-image effects.
    neuron = _reference_neuron("TOKEN_MIXER", inner, share=share).double()
    values = torch.randn(2, 101, 32, requires_grad=True, dtype=torch.double)

    def run(images):
        return neuron(TransformerEncoderLayerState(hidden=images)).hidden

    with ForwardSchedule.freeze():
        packed = run(values)
        (gradient,) = torch.autograd.grad(packed[0].square().sum(), values)
        assert gradient[0].count_nonzero() and not gradient[1].count_nonzero()
        with torch.no_grad():
            separate = torch.cat([run(image) for image in values.split(1)])
            torch.testing.assert_close(packed, separate)
            torch.testing.assert_close(packed, run(values.flip(0)).flip(0))
            changed = values.detach().clone()
            changed[1] += 10
            torch.testing.assert_close(packed[0], run(changed)[0], rtol=0, atol=0)


def test_nested_layer_and_stack_softslot_preserve_causal_prefixes():
    from emperor.nn import ForwardSchedule
    from tests.model_packages.test_memory_expert_parity import (
        configuration,
        inputs_for,
        run_model,
    )

    name = "gpt/linear"
    config = configuration(name, stack_compression_slots=3, layer_compression_slots=2)
    model = model_package(name).build_model(config).eval()
    tokens = inputs_for(name)
    changed = tokens.clone()
    changed[:, 2:] = 6
    with torch.no_grad(), ForwardSchedule.freeze():
        prefix = run_model(model, name, tokens)[0][:, :2]
        torch.testing.assert_close(run_model(model, name, changed)[0][:, :2], prefix)
        torch.testing.assert_close(run_model(model, name, tokens[:, :2])[0], prefix)
