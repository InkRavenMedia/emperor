from copy import deepcopy
from dataclasses import fields, replace

import pytest
import torch

from emperor.compression import CompressionConfig
from emperor.layers import (
    AppendOnlyThoughtRecurrentConfig,
    CallStackRecurrentConfig,
    DampedFixedPointSolverConfig,
    DenoisedBlocksRecurrentConfig,
    EnergyDescentRecurrentConfig,
    EvolvingGraphRecurrentConfig,
    FixedPointRecurrentConfig,
    FlowReasoningRecurrentConfig,
    GlobalWorkspaceRecurrentConfig,
    GuidedParticlesRecurrentConfig,
    LatentProgramRecurrentConfig,
    LatentTreeRecurrentConfig,
    LayerNormPositionOptions,
    LayerState,
    MultiRateRecurrentConfig,
    NormalizationOptions,
    PredictiveCorrectionRecurrentConfig,
    SegmentMemoryRecurrentConfig,
    SynchronyRecurrentConfig,
)
from support.layers import linear_stack_config
from support.recurrent import RecordingBlockConfig

_TEMPLATES = (
    MultiRateRecurrentConfig(
        minimum_rate=0.25,
        jitter_factor=1.2,
        rms_epsilon=0.01,
        initialization_standard_deviation=0.0,
    ),
    FixedPointRecurrentConfig(initialization_standard_deviation=0.25),
    GlobalWorkspaceRecurrentConfig(workspace_slots=3, gated_workspace_flag=False),
    EnergyDescentRecurrentConfig(step_size=0.2, noise_scale=0.04),
    FlowReasoningRecurrentConfig(solution_classes=3, belief_updates_per_interval=3),
    SegmentMemoryRecurrentConfig(segment_length=3, detach_memory_flag=True),
    EvolvingGraphRecurrentConfig(edge_slots=2, edge_dim=5),
    GuidedParticlesRecurrentConfig(particle_count=2, resampling_threshold=0.0),
    SynchronyRecurrentConfig(history_length=3),
    LatentProgramRecurrentConfig(max_support_pairs=5, stop_update_gradient_flag=False),
    CallStackRecurrentConfig(max_stack_depth=7, teacher_forcing_probability=0.0),
    AppendOnlyThoughtRecurrentConfig(constant_pause_flag=True, max_prefix_calls=1024),
    LatentTreeRecurrentConfig(discount=0.0, normalize_latents_flag=False),
    DenoisedBlocksRecurrentConfig(intervals_per_block=2, block_slots=3),
    PredictiveCorrectionRecurrentConfig(feedback_weight=0.0, upper_step_size=0.5),
)


@pytest.mark.parametrize(
    "config_type",
    [type(template) for template in _TEMPLATES] + [DampedFixedPointSolverConfig],
)
def test_empty_reasoning_template_has_only_documented_omissions(config_type):
    template = config_type()
    for field in fields(template):
        assert field.metadata["help"].strip(), field.name
        assert field.default is None, field.name
        assert getattr(template, field.name) is None, field.name


def test_method_defaults_leave_processor_binding_to_the_caller():
    for config in (AppendOnlyThoughtRecurrentConfig(), SegmentMemoryRecurrentConfig()):
        assert not config.with_defaults().native_sequence_block()
    correction = PredictiveCorrectionRecurrentConfig().with_defaults()
    assert correction.missing_transition_config_fields() == ("block_config",)
    block = linear_stack_config(4, bias_flag=False)
    bound = replace(correction, block_config=block)
    assert bound.missing_transition_config_fields() == ()
    assert bound.upper_block_config is None


def test_method_defaults_preserve_the_inherited_compression_scorer():
    compression = CompressionConfig(max_slots=2)
    template = MultiRateRecurrentConfig(
        output_dim=4,
        block_config=linear_stack_config(4, bias_flag=False),
        compression_config=compression,
    )
    effective = template.with_defaults()
    resolved = effective.resolve_compression_config()
    scorer = resolved.scorer_config
    assert (scorer.input_dim, scorer.output_dim, scorer.bias_flag) == (4, 2, False)
    assert template.minimum_rate is None and effective.minimum_rate == 1 / 49
    assert compression.scorer_config is None


@pytest.mark.parametrize("template", _TEMPLATES, ids=lambda cfg: type(cfg).__name__)
def test_dimension_only_override_preserves_all_supplied_reasoning_options(template):
    base = replace(
        template,
        input_dim=4,
        output_dim=4,
        initial_iterations=2,
        max_steps=2,
        iteration_increment=1,
        forward_calls_before_iteration_increment=1,
        recurrent_layer_norm_position=LayerNormPositionOptions.DISABLED,
        recurrent_normalization=NormalizationOptions.RMS_NORM,
        block_config=linear_stack_config(4, bias_flag=True),
    )
    override = type(base)(output_dim=4)
    original = deepcopy((base, override))
    owner = base.registry_owner()
    owner.VALIDATOR.validate_config(base)
    direct = base.build()
    rebound = replace(base, output_dim=None).build(override)
    assert (base, override) == original
    for field in fields(template):
        supplied = getattr(template, field.name)
        if supplied is not None:
            assert getattr(rebound.cfg, field.name) == supplied, field.name
    assert rebound.cfg == direct.cfg
    assert (
        rebound.state_dict()._metadata[""]["emperor_recurrent_v1"]
        == (direct.state_dict()._metadata[""]["emperor_recurrent_v1"])
    )


def test_partial_solver_override_and_nested_policy_replacement_have_distinct_scopes():
    policy = DampedFixedPointSolverConfig(
        tolerance=0.0, patience=33, tokenwise_residual_flag=False
    )
    changed = policy.build(DampedFixedPointSolverConfig(damping=0.5))
    assert changed.initial_damping == 0.5
    assert changed.tolerance == 0.0 and changed.patience == 33
    assert changed.tokenwise is False
    assert policy.damping is None

    template = FixedPointRecurrentConfig(
        input_dim=4,
        output_dim=4,
        max_steps=1,
        initial_iterations=1,
        iteration_increment=1,
        forward_calls_before_iteration_increment=1,
        recurrent_layer_norm_position=LayerNormPositionOptions.DISABLED,
        recurrent_normalization=NormalizationOptions.RMS_NORM,
        block_config=RecordingBlockConfig(),
        solver_config=policy,
        initialization_standard_deviation=0.5,
    )
    replacement = DampedFixedPointSolverConfig(damping=0.5)
    model = template.build(FixedPointRecurrentConfig(solver_config=replacement))
    assert model.cfg.initialization_standard_deviation == 0.5
    assert model.cfg.solver_config.damping == 0.5
    assert model.cfg.solver_config.tolerance == 1e-4
    assert model.cfg.solver_config.patience == 5
    assert replacement.tolerance is None and policy.tolerance == 0.0


def test_explicit_false_and_zero_override_only_the_selected_tree_settings():
    base = LatentTreeRecurrentConfig(
        input_dim=4,
        output_dim=4,
        max_steps=1,
        initial_iterations=1,
        iteration_increment=1,
        forward_calls_before_iteration_increment=1,
        recurrent_layer_norm_position=LayerNormPositionOptions.DISABLED,
        recurrent_normalization=NormalizationOptions.RMS_NORM,
        block_config=RecordingBlockConfig(),
        tree_depth=3,
        discount=0.75,
        normalize_latents_flag=True,
        residual_transition_flag=False,
    )
    assert LatentTreeRecurrentConfig().bounded_node_count() == 7
    assert base.bounded_node_count() == 15
    changed = base.build(
        LatentTreeRecurrentConfig(discount=0.0, normalize_latents_flag=False)
    )
    assert changed.cfg.tree_depth == 3 and changed.cfg.action_count == 2
    assert changed.cfg.discount == 0.0 and changed.cfg.normalize_latents_flag is False
    assert changed.cfg.residual_transition_flag is False
    reset_depth = base.build(LatentTreeRecurrentConfig(tree_depth=2))
    assert reset_depth.cfg.tree_depth == 2 and reset_depth.cfg.discount == 0.75
    assert base.tree_depth == 3
    assert base.action_count is None and base.discount == 0.75
    with pytest.raises((TypeError, ValueError), match="tree_depth"):
        base.build(LatentTreeRecurrentConfig(tree_depth=0))


@pytest.mark.parametrize(
    "variant, extra, probes",
    [
        (MultiRateRecurrentConfig, {}, 2),
        (FixedPointRecurrentConfig, {}, 1),
        (GlobalWorkspaceRecurrentConfig, {}, 2),
        (EnergyDescentRecurrentConfig, {}, 2),
        (FlowReasoningRecurrentConfig, {"solution_classes": 3}, 4),
    ],
)
def test_caller_loss_remains_differentiable_through_the_untracked_prefix(
    variant, extra, probes
):
    model = (
        variant(
            input_dim=4,
            output_dim=4,
            max_steps=2,
            initial_iterations=2,
            iteration_increment=1,
            forward_calls_before_iteration_increment=1,
            no_gradient_transition_count=1,
            block_config=RecordingBlockConfig(),
            recurrent_layer_norm_position=LayerNormPositionOptions.DISABLED,
            recurrent_normalization=NormalizationOptions.RMS_NORM,
            **extra,
        )
        .build()
        .eval()
    )
    x = torch.randn(2, 3, 4)
    incoming = torch.tensor(0.125, requires_grad=True)
    result = model(LayerState(x, loss=incoming))
    assert result.loss.item() == 0.125 + probes * 0.25
    assert result.loss.requires_grad
    assert torch.autograd.grad(result.loss, incoming)[0].item() == 1


@pytest.mark.parametrize(
    "variant, extra",
    [
        (MultiRateRecurrentConfig, {}),
        (FixedPointRecurrentConfig, {}),
        (GlobalWorkspaceRecurrentConfig, {}),
        (EnergyDescentRecurrentConfig, {}),
        (FlowReasoningRecurrentConfig, {"solution_classes": 3}),
    ],
)
def test_role_preserves_sequence_layout_for_a_direct_rank_three_adaptive_stack(
    variant, extra
):
    from emperor._validation import RecurrentSlotLayout
    from models._projection_model import default_adaptive_projection
    from support.layers import linear_stack_config

    config = linear_stack_config(32, bias_flag=True)
    config.layer_config.layer_model_config = default_adaptive_projection(
        hidden_dim=8, num_layers=2
    )
    model = (
        variant(
            input_dim=32,
            output_dim=32,
            max_steps=2,
            initial_iterations=2,
            iteration_increment=1,
            forward_calls_before_iteration_increment=1,
            block_config=config,
            recurrent_layer_norm_position=LayerNormPositionOptions.DISABLED,
            recurrent_normalization=NormalizationOptions.RMS_NORM,
            **extra,
        )
        .build()
        .eval()
    )
    x = torch.randn(2, 4, 32, requires_grad=True)
    saved = RecurrentSlotLayout.current_batch_first()
    out = model(LayerState(x))
    assert out.hidden.shape == x.shape
    out.hidden.square().sum().backward()
    generator = model.block_model.layers[0].model.adaptive_behaviour.bias_model
    assert any(
        p.grad is not None and p.grad.isfinite().all() and p.grad.abs().sum() > 0
        for p in generator.parameters()
    )
    assert RecurrentSlotLayout.current_batch_first() is saved


def test_workspace_bounds_owned_allocations_before_slot_creation_or_score_products():
    common = dict(
        input_dim=4,
        output_dim=4,
        max_steps=1,
        initial_iterations=1,
        iteration_increment=1,
        forward_calls_before_iteration_increment=1,
        block_config=RecordingBlockConfig(),
        recurrent_layer_norm_position=LayerNormPositionOptions.DISABLED,
        recurrent_normalization=NormalizationOptions.RMS_NORM,
        max_workspace_elements=24,
    )
    with pytest.raises(ValueError, match="max_workspace_elements"):
        GlobalWorkspaceRecurrentConfig(**common, workspace_slots=7).build()
    model = GlobalWorkspaceRecurrentConfig(**common, workspace_slots=2).build()
    with pytest.raises(ValueError, match="max_workspace_elements"):
        model(LayerState(torch.ones(2, 8, 4)))
    assert not model.block_model.calls


@pytest.mark.parametrize("adaptive", [False, True])
def test_masked_direct_experts_preserve_padding_layout_and_auxiliary_gradients(
    adaptive,
):
    from emperor.attention import AttentionLayerState
    from support.hierarchical_embedding import moe_config

    config = MultiRateRecurrentConfig(
        input_dim=32,
        output_dim=32,
        max_steps=2,
        initial_iterations=2,
        iteration_increment=1,
        forward_calls_before_iteration_increment=1,
        block_config=moe_config(32, 32, adaptive=adaptive),
        recurrent_layer_norm_position=LayerNormPositionOptions.DISABLED,
        recurrent_normalization=NormalizationOptions.RMS_NORM,
    )
    model = config.build().eval()
    x = torch.randn(2, 4, 32, requires_grad=True)
    mask = torch.tensor([[False, False, True, True], [True, True, True, True]])
    result = model(AttentionLayerState(hidden=x, key_padding_mask=mask))
    assert result.key_padding_mask is mask and result.hidden.shape == x.shape
    trimmed = model(AttentionLayerState(hidden=x[:1, :2]))
    torch.testing.assert_close(result.hidden[:1, :2], trimmed.hidden)
    result.hidden[:1, :2].sum().backward()
    assert x.grad[0, :2].abs().sum() > 0 and x.grad[mask].count_nonzero() == 0


@pytest.mark.parametrize(
    "variant,extra",
    [
        (FixedPointRecurrentConfig, {}),
        (EnergyDescentRecurrentConfig, {}),
        (FlowReasoningRecurrentConfig, {"solution_classes": 3}),
        (GlobalWorkspaceRecurrentConfig, {}),
    ],
)
def test_full_context_variant_rejects_implicit_decoder(variant, extra):
    from emperor.transformer import TransformerDecoderLayerState

    model = (
        variant(
            input_dim=4,
            output_dim=4,
            max_steps=2,
            initial_iterations=2,
            iteration_increment=1,
            forward_calls_before_iteration_increment=1,
            block_config=RecordingBlockConfig(),
            recurrent_layer_norm_position=LayerNormPositionOptions.DISABLED,
            recurrent_normalization=NormalizationOptions.RMS_NORM,
            **extra,
        )
        .build()
        .eval()
    )
    with pytest.raises(ValueError, match="causal|decoder"):
        model(TransformerDecoderLayerState(torch.randn(2, 3, 4)))
    assert not model.block_model.calls
