"""Public CLI and synthetic C10 routing / C03 encoder acceptance checks."""

import argparse
import json
from contextlib import ExitStack
from dataclasses import replace
from functools import cache
from pathlib import Path

import pytest
import torch

from emperor.augmentations.adaptive_parameters import (
    LowRankDynamicWeightConfig,
    MatrixWeightsMixtureConfig,
    OuterProductDynamicWeightConfig,
)
from emperor.layers import LayerStackConfig
from emperor.linears import LinearLayerConfig
from model_runtime.inspection import (
    InspectionError,
    InspectionRequest,
    configuration_schema,
)
from model_runtime.inspection.materialization import materialize_configuration
from model_runtime.inspection.model_graph import module_details
from model_runtime.packages.runtime_defaults import RuntimeDefaultsError
from models.catalog import model_package
from models.config_overrides import (
    add_config_override_arguments,
    extract_config_overrides,
)

ROLES = (
    "recurrent_halting",
    "cluster_halting",
    "residual_query",
    "cluster_residual_query",
)
PACKAGE = model_package("vit/expert_linear_adaptive")
assert PACKAGE is not None

# Only model and image settings. No external records, inputs, trainers or checkpoints.
BASE = dict(
    hidden_dim=32,
    batch_size=4,
    input_channels=3,
    image_height=32,
    image_patch_size=5,
    image_patch_stride=3,
    image_patch_embedding="LINEAR",
    objective="BOTH",
    classifier_head_option="ADAPTIVE_LINEAR",
    reconstruction_head_option="ADAPTIVE_LINEAR",
    classifier_head_bank_size=12,
    reconstruction_head_bank_size=48,
    reconstruction_loss_weight=4.0,
    mixed_image_sources="mnist,fashion-mnist,cifar10,cifar100,svhn,image-net32",
    mask_ratio=0.5,
    mask_block_size=4,
    sequence_expansion_flag=False,
    stack_num_layers=2,
    stack_dropout_probability=0.1,
    layer_norm_position="AFTER",
    submodule_stack_layer_norm_position="AFTER",
    num_experts=4,
    attention_option="SelfAttentionConfig",
    attn_num_heads=4,
    attn_bias_flag=False,
    attn_chunk_size=3,
    attn_stack_activation="DISABLED",
    attn_stack_apply_output_postprocessing_flag=False,
    attn_source_memory_flag=True,
    attn_source_memory_chunk_size=5,
    attn_source_memory_grouping_method="SumGroupingConfig",
    attn_source_memory_model_option="ADAPTIVE_LINEAR",
    attn_grouping_input_order="SEQUENCE_FIRST",
    attn_grouping_method="SumGroupingConfig",
    attn_grouping_scope="SEQUENCE",
    attn_grouping_sequence_length=30,
    expert_option="SoftMixtureOfExpertsConfig",
    soft_moe_num_experts=14,
    soft_moe_slots_per_expert=4,
    soft_moe_scoring_hidden_dim=32,
    soft_moe_scoring_num_layers=2,
    expert_bias_flag=True,
    expert_stack_num_layers=1,
    ff_bias_flag=True,
    ff_num_layers=1,
    ff_stack_activation="GELU",
    ff_stack_apply_output_postprocessing_flag=False,
    ff_stack_hidden_dim=32,
    ff_stack_layer_norm_position="DISABLED",
    bias_option="GeneratorDynamicBiasConfig",
    bias_option_flag=True,
    diagonal_option_flag=False,
    mask_option_flag=False,
    router_diagonal_option_flag=False,
    weight_option_flag=True,
    weight_option="MatrixWeightsMixtureConfig",
    weight_mixture_num_experts=48,
    weight_mixture_router_generator_stack_independent_flag=True,
    weight_mixture_router_generator_stack_num_layers=5,
    weight_mixture_router_generator_stack_residual_connection_option="WeightedResidualConfig",
    weight_mixture_router_generator_stack_residual_model_flag=False,
    weight_normalization_learnable_scale_flag=False,
    weight_normalization_position_option="DISABLED",
    generator_depth=5,
    adaptive_generator_stack_activation="GELU",
    adaptive_generator_stack_hidden_dim=32,
    adaptive_generator_stack_num_layers=5,
    adaptive_generator_stack_last_layer_bias_option="DISABLED",
    adaptive_generator_stack_layer_norm_position="BEFORE",
    adaptive_generator_stack_normalization="RMS_NORM",
    adaptive_generator_stack_residual_connection_option="WeightedResidualConfig",
    adaptive_generator_stack_residual_model_flag=False,
    cluster_flag=True,
    cluster_routing_mode="LEARNED",
    cluster_adaptive_router_flag=True,
    cluster_terminal_top_k=2,
    cluster_max_steps=7,
    cluster_routing_balance_loss_weight=0.01,
    cluster_x_axis_total_neurons=11,
    cluster_y_axis_total_neurons=11,
    cluster_z_axis_total_neurons=1,
    cluster_initial_x_axis_total_neurons=3,
    cluster_initial_y_axis_total_neurons=3,
    cluster_initial_z_axis_total_neurons=1,
    cluster_growth_threshold=100000,
    cluster_growth_local_maturity_flag=True,
    cluster_growth_warmup_steps=20000,
    cluster_nucleus_compression_flag=True,
    cluster_nucleus_compression_option="SOFT_SLOT",
    cluster_nucleus_compression_slots=32,
    cluster_nucleus_compression_restoration_option="DECOMPRESS",
    recurrent_flag=True,
    recurrent_composition_option="RecurrentLayerConfig",
    recurrent_initial_iterations=2,
    recurrent_max_steps=4,
    recurrent_iteration_increment=1,
    recurrent_forward_calls_before_iteration_increment=20000,
    recurrent_smooth_iteration_growth_flag=True,
    recurrent_no_gradient_transition_count=0,
    recurrent_compression_option="SOFT_SLOT",
    recurrent_compression_slots=12,
    recurrent_compression_restoration_option="DECOMPRESS",
    recurrent_stack_halting_flag=True,
    recurrent_min_steps=2,
    recurrent_ponder_cost_weight=0.0,
    recurrent_halting_option="AdaptiveComputationTimeConfig",
    recurrent_halting_threshold=0.999,
    recurrent_halting_hidden_state_mode="RAW",
    cluster_halting_flag=True,
    cluster_halting_owner="WINNING_NEURON",
    cluster_halting_min_steps=2,
    cluster_halting_ponder_cost_weight=0.0,
    cluster_halting_hidden_state_mode="RAW",
    cluster_halting_option="AdaptiveComputationTimeConfig",
    cluster_halting_threshold=0.999,
    recurrent_residual_connection_option="AttentionResidualConfig",
    recurrent_residual_model_flag=True,
    recurrent_residual_share_model_flag=True,
    recurrent_residual_block_size=1,
    recurrent_residual_rms_norm_epsilon=1e-6,
    cluster_attention_residual_flag=True,
)


def role_options(role, **changes):
    gate = role.endswith("halting")
    settings = dict(
        model_option="ADAPTIVE_LINEAR",
        stack_hidden_dim=32,
        stack_num_layers=2 if gate else 1,
        stack_activation="GELU",
        stack_layer_norm_position="DISABLED",
        stack_normalization="RMS_NORM",
        stack_dropout_probability=0.0,
        stack_last_layer_bias_option="DISABLED" if gate else "ENABLED",
        stack_apply_output_postprocessing_flag=False,
        stack_bias_flag=True,
        weight_option_flag=True,
        weight_option="MatrixWeightsMixtureConfig",
        weight_mixture_num_experts=12,
        bias_option_flag=True,
        bias_option="GeneratorDynamicBiasConfig",
        adaptive_generator_stack_hidden_dim=32,
        adaptive_generator_stack_num_layers=5,
        adaptive_generator_stack_activation="GELU",
        adaptive_generator_stack_layer_norm_position="BEFORE",
        adaptive_generator_stack_normalization="RMS_NORM",
        adaptive_generator_stack_weighted_residual_flag=True,
        adaptive_generator_stack_last_layer_bias_option="DISABLED",
        adaptive_generator_stack_apply_output_postprocessing_flag=False,
    )
    return {
        f"{role}_{key}": val
        for key, val in (settings | changes).items()
        if val is not None
    }


def settings(**replacements):
    result = BASE.copy()
    for role in ROLES:
        result.update(replacements.get(role, role_options(role)))
    return result


@cache
def cli():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    return parser, add_config_override_arguments(parser, PACKAGE)


def parse(values):
    parser, destinations = cli()
    args = [
        item
        for name, value in values.items()
        for item in ("--" + name.replace("_", "-"), str(value))
    ]
    parsed = parser.parse_args(args)
    return extract_config_overrides(parsed, PACKAGE, destinations)[0]


def resolve(values):
    spec = PACKAGE.runtime_defaults_spec
    typed = parse(values)
    serialized = spec.serialize_overrides(typed)
    assert spec.parse_overrides(serialized) == typed
    request = InspectionRequest(
        preset="BASELINE",
        dataset="MixedImagePretrainingExtended",
        experiment_task="image-classification-reconstruction",
        overrides=serialized,
    )
    return materialize_configuration(PACKAGE, request).configuration


def roles(cfg):
    cluster = cfg.experiment_config.encoder_config
    inner = cluster.neuron_config.nucleus_config.model_config
    return dict(
        zip(
            ROLES,
            (
                inner.halting_config.halting_gate_config,
                cluster.halting_config.halting_gate_config,
                inner.residual_config.model_config,
                cluster.neuron_config.sequence_residual_config.model_config,
            ),
            strict=True,
        )
    )


def test_four_role_cli_contract():
    fields = {field.key: field for field in configuration_schema(PACKAGE).fields}
    assert fields["CLUSTER_HALTING_OWNER"].default == "CLUSTER"
    granularity = fields["CLUSTER_HALTING_GRANULARITY"]
    assert granularity.default == "SEQUENCE"
    assert granularity.choices == ("SEQUENCE", "TOKEN")
    rules = {rule.key: rule.values for rule in granularity.applicable_when}
    assert rules["CLUSTER_HALTING_OWNER"] == ("WINNING_NEURON",)
    assert fields["CLUSTER_RESIDUAL_QUERY_MODEL_OPTION"].default is None
    for name in settings():
        if name.startswith(ROLES):
            assert name.upper() in fields, name
    cfg = resolve(settings())
    assert cfg.experiment_config.encoder_config.halting_granularity.name == "SEQUENCE"
    for name, model in roles(cfg).items():
        assert isinstance(model, LayerStackConfig), name
        assert model.num_layers == (2 if name.endswith("halting") else 1)
        assert (
            model.layer_config.layer_model_config.adaptive_augmentation_config.weight_config.num_experts
            == 12
        )


def test_token_granularity_cli_scope_and_round_trip():
    args = settings() | {"cluster_halting_granularity": "TOKEN"}
    resolved = resolve(args)
    assert resolved.experiment_config.encoder_config.halting_granularity.name == "TOKEN"
    with pytest.raises(InspectionError, match="WINNING_NEURON"):
        resolve(args | {"cluster_halting_owner": "CLUSTER"})
    with pytest.raises(InspectionError, match="beam width one"):
        resolve(args | {"cluster_beam_width": 2})
    for package in ("gpt/expert_linear_adaptive", "linears/linear"):
        supported = model_package(package).runtime_defaults_spec.supported_keys
        assert "CLUSTER_HALTING_GRANULARITY" not in supported


def build_role(cfg, name):
    """Supply the same width overrides the owning pipeline would bind."""
    cluster = cfg.experiment_config.encoder_config
    inner = cluster.neuron_config.nucleus_config.model_config
    if name.endswith("halting"):
        gate = (inner if name == "recurrent_halting" else cluster).halting_config
        return gate.build(type(gate)(input_dim=cfg.hidden_dim)).halting_gate_model
    reader = (
        inner.residual_config
        if name == "residual_query"
        else cluster.neuron_config.sequence_residual_config
    )
    return reader.build(type(reader)(residual_dim=cfg.hidden_dim))


def run_role(cfg, name):
    module = build_role(cfg, name)
    if name.endswith("halting"):
        out = module.forward_hidden(torch.randn(3, 32))
        assert out.shape == (3, 1)
    else:
        data = torch.randn(3, 7, 32)
        previous = torch.randn_like(data)
        out = module(data, previous, residual_state=module.new_state(previous))
        assert out.shape == data.shape
        module = module.query_model
    assert out.isfinite().all()
    out.square().mean().backward()
    assert any(
        p.grad is not None and p.grad.isfinite().all() and p.grad.abs().sum() > 0
        for p in module.parameters()
    )
    return module


@cache
def reference():
    return resolve(settings())


@pytest.mark.parametrize("role", ROLES)
@pytest.mark.parametrize(
    "change",
    [
        "stack",
        "generator",
        "stack_width",
        "generator_width",
        "bank",
        "outer",
        "low_rank",
        "bias",
        "linear",
        "plain_stack",
    ],
)
def test_swap_one_role(role, change):
    changes = {
        "stack": dict(stack_num_layers=4),
        "generator": dict(adaptive_generator_stack_num_layers=4),
        "stack_width": dict(stack_num_layers=4, stack_hidden_dim=24),
        "generator_width": dict(adaptive_generator_stack_hidden_dim=16),
        "bank": dict(weight_mixture_num_experts=24),
        "bias": dict(bias_option_flag=False, bias_option=None),
        "outer": dict(
            weight_option="OuterProductDynamicWeightConfig",
            weight_mixture_num_experts=None,
            generator_depth=1,
        ),
        "low_rank": dict(
            weight_option="LowRankDynamicWeightConfig",
            weight_mixture_num_experts=None,
            generator_depth=2,
        ),
    }
    if change == "linear":
        replacement = {role + "_model_option": "LINEAR"}
    elif change == "plain_stack":
        replacement = {
            role + "_model_option": "LINEAR_STACK",
            role + "_stack_num_layers": 4,
        }
    else:
        replacement = role_options(role, **changes[change])
    cfg = resolve(settings(**{role: replacement}))
    before = reference()
    for other in ROLES:
        assert (roles(cfg)[other] == roles(before)[other]) is (other != role)

    def backbone(config):
        return config.experiment_config.encoder_config.neuron_config.nucleus_config.model_config.block_config

    assert backbone(cfg) == backbone(before)
    assert cfg.classifier_head_config == before.classifier_head_config
    assert cfg.reconstruction_head_config == before.reconstruction_head_config
    target = run_role(cfg, role)
    if change in {"stack", "stack_width", "plain_stack"}:
        assert len(target) == 4
        if change != "plain_stack":
            assert target.cfg.hidden_dim == (24 if change == "stack_width" else 32)
            for layer in target:
                weights = layer.model.adaptive_behaviour.weight_model
                assert len(weights.model) == 5
                assert weights.parameter_bank.size(0) == 12
    elif change == "linear":
        template = roles(cfg)[role]
        if isinstance(template, LayerStackConfig):
            assert template.num_layers == 1
            template = template.layer_config.layer_model_config
        assert type(template) is LinearLayerConfig
        # Switch the same invocation back to C03. No selector state should leak.
        original = settings(**{role: replacement}) | role_options(role)
        replay = resolve(original)
        assert roles(replay) == roles(before)
        restored = run_role(replay, role)
        assert isinstance(
            restored[0].model.adaptive_behaviour.weight_model.cfg,
            MatrixWeightsMixtureConfig,
        )
        assert sum(p.numel() for p in restored.parameters()) > sum(
            p.numel() for p in target.parameters()
        )
    else:
        augmentation = target[0].model.adaptive_behaviour
        weights = augmentation.weight_model
        if change == "bank":
            assert weights.parameter_bank.shape == (24, 32, 32)
        if change == "bias":
            assert augmentation.bias_model is None
        if change in {"generator", "generator_width"}:
            assert len(target) == (2 if role.endswith("halting") else 1)
            for component in (weights, augmentation.bias_model):
                assert len(component.model) == (4 if change == "generator" else 5)
                assert component.model.cfg.hidden_dim == (
                    16 if change == "generator_width" else 32
                )
        if change in {"outer", "low_rank"}:
            expected = (
                OuterProductDynamicWeightConfig
                if change == "outer"
                else LowRankDynamicWeightConfig
            )
            assert isinstance(weights.cfg, expected)
            for generator in (weights.input_model, weights.output_model):
                assert len(generator.model) == 5
                assert generator.generator_depth == (1 if change == "outer" else 2)


def test_full_synthetic_c10_c03():
    with torch.random.fork_rng():
        torch.manual_seed(211)
        model = PACKAGE.build_model(resolve(settings())).eval()
        cluster = model.network.encoder.transformer
        assert cluster.max_steps == 7 and len(cluster.cluster) == 9
        assert cluster.halting_model is None
        details = module_details(cluster)
        assert (
            details["halting"] is True and details["haltingOwner"] == "WINNING_NEURON"
        )
        assert details["haltingGranularity"] == "SEQUENCE"
        assert details["routeQuery"] == "LayerStackConfig"
        gates, readers, seen = [], [], set()

        def watch(name, module, length):
            def check(module, args):
                hidden = args[0].hidden if hasattr(args[0], "hidden") else args[0]
                assert hidden.shape[-2:] == (length, 32)
                seen.add(name)

            module.register_forward_pre_hook(check)

        for neuron in cluster.cluster.values():
            recurrent = neuron.nucleus.model
            assert len(recurrent.step.block_model.layers) == 2
            assert (
                neuron.sequence_compressor.option.name
                == recurrent.step.compressor.option.name
                == "SOFT_SLOT"
            )
            for layer in recurrent.step.block_model.layers:
                projector = layer.model.self_attention_layer.model.projector
                for name in ("query_model", "key_model", "value_model"):
                    bank = getattr(projector, name)[
                        0
                    ].model.adaptive_behaviour.weight_model.parameter_bank
                    assert bank.shape == (48, 32, 32)
            inner = recurrent.pipeline.residual.connection
            assert all(
                recurrent.pipeline.residual_schedule.connection_for_transition(
                    inner, step
                )
                is inner
                for step in range(4)
            )
            readers.extend((inner, neuron.sequence_residual))
            gates.extend((recurrent.pipeline.halting.model, neuron.route_halting_model))
            watch("visit", neuron, 101)
            watch("nucleus", neuron.nucleus, 32)
            watch("block", recurrent.step.block_model, 12)
            watch("inner", inner.query_model, 32)
            watch("outer", neuron.sequence_residual.query_model, 101)
            gates[-2].halting_gate_model.register_forward_pre_hook(
                lambda module, args: seen.add("inner_gate")
            )
        assert len(gates) == len(readers) == 18
        for gate in gates:
            assert gate.min_steps == 2 and gate.threshold == 0.999
            assert gate.hidden_state_mode.name == "RAW" and gate.ponder_cost_weight == 0
            assert sum(p.numel() for p in gate.parameters()) == 28620
            assert len(gate.halting_gate_model) == 2
            for index, width in enumerate((32, 1)):
                projection = gate.halting_gate_model[index].model
                aug = projection.adaptive_behaviour
                assert aug.weight_model.parameter_bank.shape == (12, 32, width)
                assert len(aug.weight_model.model) == 5
                assert (aug.bias_model is not None) == (index == 0)
                assert (projection.bias_params is not None) == (index == 0)
        for reader in readers:
            assert sum(p.numel() for p in reader.parameters()) == 23496
            assert reader.query is None
            aug = reader.query_model[0].model.adaptive_behaviour
            assert aug.weight_model.parameter_bank.shape == (12, 32, 32)
            assert len(aug.weight_model.model) == 5 and aug.bias_model is not None
        ptrs = [p.data_ptr() for module in gates + readers for p in module.parameters()]
        assert len(set(ptrs)) == len(ptrs)
        assert sum(p.numel() for p in model.parameters() if p.requires_grad) == 45204471
        images = torch.randn(4, 3, 32, 32)
        with torch.no_grad():
            for progress in (0, 19999, 50000):
                seen.clear()
                for neuron in cluster.cluster.values():
                    neuron.nucleus.model.recurrent_iteration_schedule.forward_call_progress.fill_(
                        progress
                    )
                logits, rgb, aux = model.network(images)
                assert logits.shape == (4, 1140)
                assert rgb.shape == images.shape
                assert all(t is None or t.isfinite().all() for t in (logits, rgb, aux))
                assert {"visit", "nucleus", "block", "inner", "outer"} <= seen
                assert ("inner_gate" in seen) == (progress == 50000)
        _check_joint_gradients(model, cluster, images[:1], gates, readers)


def _check_joint_gradients(model, cluster, image, gates, readers):
    # Force occupied destinations only in this sensitivity check. All encoder,
    # query, ACT, sampler and image-head parameters are real. Constrain the
    # logits to avoid accidental first-score crossing at initialization.
    def occupied_pair(module, args, output):
        hidden, weights, _, loss = output
        coords = cluster.entry_coordinates[:2].expand(len(hidden), 2, 3)
        return hidden, weights, coords, loss

    def bounded_logits(module, args, output):
        return replace(output, hidden=output.hidden.tanh() * 0.05 + 0.15)

    for site in cluster.cluster.values():
        site.terminal.register_forward_hook(occupied_pair)
    for gate in gates:
        gate.halting_gate_model.register_forward_hook(bounded_logits)
    logits, rgb, _ = model.network(image)
    loss = logits.square().mean() + rgb.square().mean()
    groups = [gates[0::2], gates[1::2], readers[0::2], readers[1::2]]
    loss.backward()
    for modules in groups:
        params = [
            p
            for m in modules
            for p in (m.query_model if hasattr(m, "query_model") else m).parameters()
        ]
        grads = [parameter.grad for parameter in params]
        assert any(g is not None and g.abs().sum() > 0 for g in grads)
        assert all(g is None or g.isfinite().all() for g in grads)


def test_token_act_four_rings_and_both_image_heads():
    """Run the joint BASELINE on one synthetic image with occupied destinations."""
    example = Path(__file__).parents[2] / "fixtures/vit_025_token_act.json"
    values = json.loads(example.read_text(encoding="utf-8"))
    values["cluster_regions"] = json.dumps(values["cluster_regions"])
    cfg = resolve(values)
    with torch.random.fork_rng(), ExitStack() as hooks:
        torch.manual_seed(225)
        net = PACKAGE.build_model(cfg).network.eval()
        cluster = net.encoder.transformer
        assert cluster.halting_granularity.name == "TOKEN"
        assert module_details(cluster)["haltingGranularity"] == "TOKEN"
        assert cluster.max_steps == 9 and len(cluster.cluster) == 9
        assert sum(p.numel() for p in net.parameters() if p.requires_grad) == 8879022

        # Capacity does not populate any ring. Add one real site of each kind
        # to this test instance, leaving the entry sampler on the original core.
        for x in range(8, 12):
            cluster.cluster[f"neuron_{x}_6_1"] = cluster.initialize_neuron(x, 6, 1)
        sites = [cluster.cluster[f"neuron_{x}_6_1"] for x in range(7, 12)]
        assert [site.nucleus_region_index for site in sites] == list(range(5))
        destinations = iter(range(7, 12))

        def occupied_pair(module, args, output):
            hidden, weights, coords, loss = output
            x = next(destinations)
            pair = coords.new_tensor([[[x, 6, 1], [x - 1, 6, 1]]])
            return hidden, weights.sort(descending=True).values, pair, loss

        scores, inputs, traced = [], [], []

        def stagger(module, args, output):
            # Keep the adaptive predictors differentiable. Each score is near
            # 0.23 except the second score for CLS and patch 1, near 0.86.
            logits = output.hidden.tanh() * 0.02 - 1.2
            if len(scores) == 1:
                logits[:2] += 3
            scores.append(logits.sigmoid())
            return replace(output, hidden=logits)

        def capture(module, args, output):
            traced.append(output)
            return output[0]

        def watch(module, values):
            def observe(module, args):
                values.append(args[0].hidden.detach())

            hooks.enter_context(module.register_forward_pre_hook(observe))

        hooks.enter_context(cluster.register_forward_pre_hook(lambda _, a: (*a, True)))
        hooks.enter_context(cluster.register_forward_hook(capture))
        for site in cluster.cluster.values():
            assert site.sequence_compressor.option.name == "TOKEN_MIXER"
            hooks.enter_context(site.terminal.register_forward_hook(occupied_pair))
        for site in sites:
            gate = site.route_halting_model.halting_gate_model
            watch(gate, inputs)
            hooks.enter_context(gate.register_forward_hook(stagger))

        # Advance only the synthetic standard site's local schedule so inner
        # ACT reaches a nonfinal score after restoring the 12-position block.
        standard = sites[2].nucleus.model
        standard.recurrent_iteration_schedule.forward_call_progress.fill_(50000)
        assert standard.step.compressor.option.name == "TOKEN_MIXER"
        inner_gate = standard.pipeline.halting.model.halting_gate_model
        latent, block, inner, context, queries = [], [], [], [], []
        watch(sites[2].nucleus, latent)
        watch(standard.step.block_model, block)
        watch(inner_gate, inner)
        for site in sites[2:]:
            watch(site, context)
            watch(site.sequence_residual.query_model, queries)
        image = torch.randn(1, 3, 32, 32, requires_grad=True)
        logits, rgb, auxiliary = net(image)
        assert logits.shape == (1, 1140) and rgb.shape == image.shape
        assert all(t is None or t.isfinite().all() for t in (logits, rgb, auxiliary))
        assert {x.shape for x in latent} == {(1, 32, 32)}
        assert {x.shape for x in block} == {(1, 12, 32)}
        assert inner[0].shape == (32, 32)
        assert [len(x) for x in inputs] == [101, 101, 99, 99, 99]
        ((encoded, trace),) = traced
        trace.validate_token_act()
        assert trace.token_depth.tolist() == [[3, 3] + [6] * 99]
        assert not trace.entry_token_act.gate_scored_mask.any()
        halts = [s.token_act.threshold_halt_mask.sum().item() for s in trace.steps]
        assert halts == [0, 2, 0, 0, 99]

        # Every later branch and residual reads the final raw CLS and patch 1.
        # Only the readout uses their frozen weighted answers.
        assert len(context) == len(queries) == 5
        for hidden in context + queries:
            assert hidden.shape == (1, 101, 32)
            torch.testing.assert_close(hidden[0, :2], inputs[1][:2])
        first = scores[0][:2]
        expected = first * inputs[0][:2] + (1 - first) * inputs[1][:2]
        torch.testing.assert_close(encoded.hidden[0, :2], expected)
        masses = torch.stack([p[-99:] for p in scores[:-1]])
        patches = torch.stack([x[-99:] for x in inputs])
        expected = (masses * patches[:-1]).sum(0) + (1 - masses.sum(0)) * patches[-1]
        torch.testing.assert_close(encoded.hidden[0, 2:], expected)

        # Inspect the readout boundary before propagating through the shared
        # dense context. Only position zero feeds the classifier.
        classification = logits.square().mean()
        reconstruction = rgb.square().mean()
        (cls_grad,) = torch.autograd.grad(
            classification, encoded.hidden, retain_graph=True
        )
        (patch_grad,) = torch.autograd.grad(
            reconstruction, encoded.hidden, retain_graph=True
        )
        assert cls_grad[:, 0].any() and not cls_grad[:, 1:].any()
        assert not patch_grad[:, 0].any() and patch_grad[:, 1:].any(dim=-1).all()
        (classification + reconstruction).backward()
        assert image.grad.isfinite().all() and image.grad.any()
        for module in (
            net.classifier,
            net.decoder,
            sites[0].route_halting_model,
            sites[2].sequence_residual.query_model,
            inner_gate,
        ):
            grads = [p.grad for p in module.parameters() if p.grad is not None]
            assert any(g.any() for g in grads)
            assert all(g.isfinite().all() for g in grads)


def test_mixed_cli_architectures_and_independent_generators():
    cfg = resolve(
        settings(
            recurrent_halting=role_options(
                "recurrent_halting",
                weight_generator_stack_num_layers=4,
                bias_generator_stack_num_layers=3,
            ),
            cluster_halting=role_options(
                "cluster_halting", weight_mixture_num_experts=24, stack_num_layers=4
            ),
            residual_query={"residual_query_model_option": "LINEAR"},
            cluster_residual_query=role_options(
                "cluster_residual_query",
                weight_option="LowRankDynamicWeightConfig",
                weight_mixture_num_experts=None,
                generator_depth=2,
            ),
        )
    )
    gates = run_role(cfg, "recurrent_halting")
    first = gates[0].model.adaptive_behaviour
    assert len(first.weight_model.model) == 4
    assert len(first.bias_model.model) == 3
    route = run_role(cfg, "cluster_halting")
    assert (
        len(route) == 4
        and route[0].model.adaptive_behaviour.weight_model.parameter_bank.size(0) == 24
    )
    assert type(roles(cfg)["residual_query"]) is LinearLayerConfig
    query = run_role(cfg, "cluster_residual_query")
    assert isinstance(
        query[0].model.adaptive_behaviour.weight_model.cfg, LowRankDynamicWeightConfig
    )


def test_cli_conflicting_aliases_and_help(capsys):
    parser, _ = cli()
    for role in ROLES:
        flag = "--" + role.replace("_", "-") + "-model-option"
        assert flag in parser.format_help()
        with pytest.raises(SystemExit):
            parser.parse_args([flag, "LINEAR", flag, "ADAPTIVE_LINEAR"])
        assert "may only be supplied once" in capsys.readouterr().err
        with pytest.raises(RuntimeDefaultsError, match="Duplicate override"):
            PACKAGE.runtime_defaults_spec.parse_overrides(
                {
                    role + "_stack_num_layers": 1,
                    role.upper() + "_STACK_NUM_LAYERS": 4,
                }
            )


@pytest.mark.parametrize("role", ROLES)
def test_structured_fallback_replayed_without_shared_objects(role):
    gate = role.endswith("halting")
    stack = dict(
        type="LayerStackConfig",
        hidden_dim=32,
        num_layers=2,
        apply_output_postprocessing_flag=False,
        last_layer_bias_option="LastLayerBiasOptions.DISABLED",
        layer_config=dict(
            type="LayerConfig",
            activation="ActivationOptions.GELU",
            layer_norm_position="LayerNormPositionOptions.DISABLED",
            dropout_probability=0.0,
            layer_model_config=dict(type="LinearLayerConfig", bias_flag=True),
        ),
    )
    key = role + "_model_config"
    custom = {key: json.dumps(stack)}
    if role == "cluster_halting":
        custom["cluster_halting_stack_num_layers"] = 4
    cfg = resolve(settings(**{role: custom}))
    assert len(run_role(cfg, role)) == (4 if role == "cluster_halting" else 2)
    with pytest.raises(InspectionError, match="either|Choose"):
        resolve(settings(**{role: {**custom, role + "_model_option": "LINEAR"}}))
    for dimension, value in (("input_dim", 24), ("output_dim", 2 if gate else 1)):
        with pytest.raises(InspectionError, match="input_dim|output_dim|width"):
            resolve(settings(**{role: {key: json.dumps(stack | {dimension: value})}}))


@pytest.mark.parametrize(
    "updates, reason",
    [
        ({"cluster_flag": False}, "cluster_flag"),
        ({"cluster_routing_mode": "SEQUENTIAL"}, "LEARNED"),
        ({"cluster_beam_width": 2}, "beam"),
        ({"cluster_halting_flag": False}, "halting_flag"),
        ({"cluster_attention_residual_flag": False}, "cluster_attention_residual_flag"),
        (
            {"cluster_halting_option": "StickBreakingConfig"},
            "AdaptiveComputationTimeConfig",
        ),
        ({"cluster_halting_ponder_cost_weight": 1.0}, "zero ponder"),
        ({"cluster_halting_model_generator_depth": 4}, "shortcut"),
        (
            {"recurrent_halting_option": "SoftHaltingConfig"},
            "AdaptiveComputationTimeConfig",
        ),
        ({"recurrent_halting_stack_num_layers": 0}, "num_layers"),
        ({"cluster_residual_query_stack_hidden_dim": 0}, "hidden_dim"),
        ({"residual_query_stack_num_layers": 0}, "num_layers"),
        (
            {"cluster_residual_query_weight_option": "OuterProductDynamicWeightConfig"},
            "mixture_num_experts",
        ),
        ({"recurrent_halting_model_option": "LINEAR"}, "ADAPTIVE_LINEAR"),
        ({"cluster_halting_output_dim": 2}, "scalar"),
    ],
)
def test_invalid_role_combinations_at_materialization(updates, reason):
    with pytest.raises(InspectionError, match=reason):
        resolve(settings() | updates)


def test_existing_cluster_shortcut_and_learned_vector_remain_available():
    args = settings(
        cluster_halting={
            "cluster_halting_model_option": "ADAPTIVE_LINEAR",
            "cluster_halting_model_generator_depth": 4,
            "cluster_halting_model_generator_width": 16,
        },
        cluster_residual_query={},
    )
    args.pop("cluster_halting_owner")
    cfg = resolve(args)
    shape = roles(cfg)
    assert shape["cluster_residual_query"] is None
    gate = shape["cluster_halting"].layer_config.layer_model_config
    weight = gate.adaptive_augmentation_config.weight_config
    assert isinstance(weight, OuterProductDynamicWeightConfig)
    assert weight.model_config.num_layers == 4
    assert weight.model_config.hidden_dim == 16
    assert shape["recurrent_halting"] == roles(reference())["recurrent_halting"]


def test_disabled_adaptive_flags_do_not_change_shortcut():
    args = settings(
        cluster_halting={
            "cluster_halting_model_option": "ADAPTIVE_LINEAR",
            "cluster_halting_model_generator_depth": 4,
        }
    )
    disabled = {
        "cluster_halting_bias_option_flag": False,
        "cluster_halting_mask_option_flag": False,
    }
    assert roles(resolve(args | disabled)) == roles(resolve(args))
    assert roles(
        resolve(
            settings(
                cluster_halting={"cluster_halting_model_option": "LINEAR", **disabled}
            )
        )
    )["cluster_halting"]


def test_disallowed_role_combinations():
    with pytest.raises(InspectionError, match="independent_flag"):
        resolve(settings() | {"recurrent_halting_stack_independent_flag": False})
    with pytest.raises(InspectionError, match="AdaptiveComputationTimeConfig"):
        resolve(
            settings(cluster_halting={"cluster_halting_model_option": "LINEAR_STACK"})
            | {
                "cluster_halting_owner": "CLUSTER",
                "cluster_halting_option": "StickBreakingConfig",
            }
        )
    with pytest.raises(InspectionError, match="bias"):
        resolve(settings() | {"cluster_halting_stack_num_layers": 1})
    with pytest.raises(InspectionError, match="weight_option"):
        resolve(settings() | {"cluster_residual_query_weight_option": "None"})


def test_documented_inspection_arguments():
    import re
    import shlex

    from models.inspection_cli import _resolve_inspection_request

    doc = Path(__file__).resolve().parents[4] / "src/models/vit/ROUTE_MODELS.md"
    if doc.is_file():
        arrays = {
            key: shlex.split(body)
            for key, body in re.findall(
                r"^(\w+)=\(\n(.*?)^\)", doc.read_text(), re.M | re.S
            )
        }
    else:

        def flags(overrides):
            return [
                token
                for name, value in overrides.items()
                for token in ("--" + name.replace("_", "-"), str(value))
            ]

        arrays = {
            "inspect_vit": [
                "--model-type",
                "vit",
                "--model",
                "expert_linear_adaptive",
                "--preset",
                "baseline",
                "--datasets",
                "MixedImagePretrainingExtended",
                "--experiment-task",
                "image-classification-reconstruction",
                "--config",
            ],
            "image": flags(BASE),
            **{name: flags(role_options(name)) for name in ROLES},
            "mixed": flags(
                {
                    "recurrent_halting_model_option": "LINEAR",
                    "cluster_halting_model_option": "ADAPTIVE_LINEAR",
                    "cluster_halting_stack_num_layers": "4",
                    "cluster_halting_stack_hidden_dim": "24",
                    "cluster_halting_stack_activation": "GELU",
                    "cluster_halting_weight_option": "OuterProductDynamicWeightConfig",
                    "cluster_halting_generator_depth": "1",
                    "cluster_halting_adaptive_generator_stack_num_layers": "4",
                    "residual_query_model_option": "ADAPTIVE_LINEAR",
                    "residual_query_stack_num_layers": "4",
                    "residual_query_stack_activation": "GELU",
                    "residual_query_weight_option": "MatrixWeightsMixtureConfig",
                    "residual_query_weight_mixture_num_experts": "24",
                    "residual_query_weight_generator_stack_num_layers": "4",
                    "residual_query_bias_option_flag": "True",
                    "residual_query_bias_option": "GeneratorDynamicBiasConfig",
                    "residual_query_bias_generator_stack_num_layers": "3",
                    "cluster_residual_query_model_option": "ADAPTIVE_LINEAR",
                    "cluster_residual_query_stack_num_layers": "1",
                    "cluster_residual_query_weight_option": "LowRankDynamicWeightConfig",
                    "cluster_residual_query_generator_depth": "2",
                }
            ),
        }

    def documented(*names):
        args = [
            token for name in ("inspect_vit", "image", *names) for token in arrays[name]
        ]
        resolved = _resolve_inspection_request(args)
        if names == ROLES:
            from model_runtime.inspection import inspect_model

            assert (
                inspect_model(resolved.package, resolved.request).parameter_count
                == 45204471
            )
        return materialize_configuration(
            resolved.package, resolved.request
        ).configuration

    cfg = documented(*ROLES)
    assert cfg.experiment_config == reference().experiment_config
    mixed = documented("mixed")
    for role in ROLES:
        assert roles(mixed)[role] != roles(cfg)[role]
        run_role(mixed, role)


def test_route_generator_override_cannot_silently_change_the_shortcut_family():
    args = settings(cluster_halting={"cluster_halting_model_option": "ADAPTIVE_LINEAR"})
    weight = roles(resolve(args))["cluster_halting"].layer_config.layer_model_config
    assert isinstance(
        weight.adaptive_augmentation_config.weight_config,
        OuterProductDynamicWeightConfig,
    )
    updated = args | {"cluster_halting_adaptive_generator_stack_num_layers": 4}
    with pytest.raises(InspectionError, match="cluster_halting_weight_option"):
        resolve(updated)
    for family in ("OuterProductDynamicWeightConfig", "MatrixWeightsMixtureConfig"):
        explicit = resolve(updated | {"cluster_halting_weight_option": family})
        model = roles(explicit)["cluster_halting"].layer_config.layer_model_config
        assert type(model.adaptive_augmentation_config.weight_config).__name__ == family
        assert model.adaptive_augmentation_config.model_config.num_layers == 4


@pytest.mark.parametrize("role", ROLES[:2])
def test_one_layer_bias_free_predictor_rejects_unusable_bias_generator(role):
    with pytest.raises(InspectionError, match="bias"):
        resolve(
            settings()
            | {
                role + "_stack_num_layers": 1,
                role + "_bias_generator_stack_num_layers": 4,
            }
        )


@pytest.mark.parametrize(
    "model", ["linear", "expert_linear", "linear_adaptive", "expert_linear_adaptive"]
)
def test_scoped_gates_and_queries_materialize_in_every_vit(model):
    package = model_package("vit/" + model)
    selected = {
        k: v
        for k, v in settings().items()
        if k.startswith((*ROLES, "recurrent_residual_", "cluster_initial_"))
        or k
        in (
            "cluster_flag",
            "cluster_routing_mode",
            "cluster_attention_residual_flag",
            "cluster_x_axis_total_neurons",
            "cluster_y_axis_total_neurons",
            "cluster_terminal_top_k",
            "cluster_max_steps",
            "recurrent_flag",
            "recurrent_stack_halting_flag",
            "recurrent_min_steps",
            "recurrent_max_steps",
            "recurrent_ponder_cost_weight",
            "recurrent_initial_iterations",
            "hidden_dim",
        )
    }
    spec = package.runtime_defaults_spec
    # Plain ViTs have a fixed recurrent ACT minimum and ponder setting.
    if not model.endswith("_adaptive"):
        selected.pop("recurrent_min_steps")
        selected.pop("recurrent_ponder_cost_weight")
    parsed = spec.parse_overrides(selected)
    cfg = package.build_configuration(
        config_overrides=spec.parse_overrides(spec.serialize_overrides(parsed))
    )
    for role, stack in roles(cfg).items():
        assert (
            stack.layer_config.layer_model_config.adaptive_augmentation_config.weight_config.num_experts
            == 12
        ), role
        run_role(cfg, role)


@pytest.mark.parametrize("dimensions", [{"input_dim": 24}, {"output_dim": 2}])
def test_custom_outer_linear_must_be_a_scalar_predictor(dimensions):
    linear = dict(type="LinearLayerConfig", bias_flag=True, **dimensions)
    with pytest.raises(InspectionError, match="input_dim|output_dim"):
        resolve(
            settings(
                cluster_halting={"cluster_halting_model_config": json.dumps(linear)}
            )
        )


def test_small_joint_projection_checkpoint_is_strict_and_replayable():
    args = settings() | {
        "cluster_initial_x_axis_total_neurons": 1,
        "cluster_initial_y_axis_total_neurons": 1,
        "cluster_terminal_top_k": 1,
    }

    def build():
        return resolve(args).experiment_config.encoder_config.build()

    cluster = build()
    state = cluster.state_dict()
    keys = [key for key in state if ".sequence_residual.query_model." in key]
    assert keys and any(".route_halting_model." in key for key in state)
    restored = build()
    restored.load_state_dict(state, strict=True)
    torch.testing.assert_close(restored.state_dict(), state)
    state.pop(keys[0])
    with pytest.raises(RuntimeError, match="query_model"):
        restored.load_state_dict(state, strict=True)
