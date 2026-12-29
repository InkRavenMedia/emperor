from dataclasses import replace

import pytest
import torch
from torch.utils.checkpoint import checkpoint

from emperor.compression import (
    Compression,
    DecoderOptions,
    SoftClusterCompressionConfig,
    SoftSlotCompressionConfig,
)
from emperor.layers import AttentionResidualConfig
from emperor.linears import LinearLayerConfig
from emperor.transformer import TransformerEncoderLayerState
from emperor.transformer.sequence_expansion import (
    ExpansionOwner,
    ExpansionPolicy,
)
from unit.test_sequence_expansion import expansion_config, recurrent_expansion_config
from unit.test_transformer import encoder_stack


def scheduled_stack(layers=12, **kwargs):
    stack = encoder_stack(embedding_dim=4, num_layers=layers)
    stack.layer_config.sequence_expansion_config = expansion_config(
        positional_embedding_config=None, policy=ExpansionPolicy(**kwargs)
    )
    attention = stack.layer_config.layer_model_config.attention_config
    attention.source_sequence_length = attention.target_sequence_length = 32
    return stack


def test_scheduled_layer_growth_and_per_row_capacity():
    model = scheduled_stack(
        owner=ExpansionOwner.LAYER, skip=2, fixed_count=2, budget=8, max_length=12
    ).build()
    inputs = torch.randn(2, 6, 4, requires_grad=True)
    state = model(
        TransformerEncoderLayerState(
            inputs, key_padding_mask=torch.arange(6) >= torch.tensor([[6], [3]])
        )
    )
    assert [r.event for r in state.sequence_expansions] == [1, 4, 7, 10]
    assert state.generated_counts.tolist() == [6, 8]
    assert state.generated_indices.tolist() == [
        list(range(6, 12)) + [-1, -1],
        list(range(3, 11)),
    ]
    assert state.birth_events.tolist()[1] == [0, 0, 0, 1, 1, 4, 4, 7, 7, 10, 10, -1]
    future = state.gather_generated_tokens(state.hidden)
    assert not torch.equal(future[0, 0], future[0, 1])
    future.sum().backward()
    assert inputs.grad.abs().sum() > 0


def compressor():
    return SoftSlotCompressionConfig(
        max_slots=3, scorer_config=LinearLayerConfig(bias_flag=True)
    )


@pytest.mark.parametrize("which", ["standard", "tiny", "hierarchical"])
def test_completed_answer_growth_and_early_gradients(which):
    cfg = recurrent_expansion_config(which, max_new_tokens=3)
    cfg.initial_iterations = 10
    setattr(
        cfg,
        dict(
            standard="max_steps", tiny="answer_update_count", hierarchical="high_cycles"
        )[which],
        10,
    )
    cfg.compression_config = compressor()
    cfg.residual_config = AttentionResidualConfig(block_size=2, rms_norm_epsilon=1e-6)
    stack = cfg.high_block_config if which == "hierarchical" else cfg.block_config
    stack.layer_config.sequence_expansion_config = expansion_config(
        positional_embedding_config=None,
        policy=ExpansionPolicy(
            owner=ExpansionOwner.RECURRENT,
            first=2,
            skip=1,
            cutoff=5,
            budget=6,
            exploration=1.0,
        ),
    )
    cfg.no_gradient_transition_count = 0
    model = cfg.build()
    inputs = torch.randn(2, 5, 4, requires_grad=True)
    state = model(TransformerEncoderLayerState(inputs))
    assert [r.event for r in state.sequence_expansions] == [2, 4]
    assert state.hidden.shape == (2, 11, 4)
    state.hidden.square().mean().backward()
    expansion = model.step.sequence_expansion
    for value in (
        inputs,
        expansion.position_scale,
        expansion.new_position_vector,
        expansion.count_predictor.weight_params,
    ):
        assert value.grad.isfinite().all() and value.grad.norm() > 0


def test_compressed_stack_grows_before_compression():
    stack = scheduled_stack(4, first=1, skip=1, fixed_count=2)
    stack.compression_config = compressor()
    stack.layer_config.residual_config = AttentionResidualConfig(
        block_size=2, rms_norm_epsilon=1e-6
    )
    model = stack.build()
    seen = []
    widths = []
    model.compressor.register_forward_hook(
        lambda m, a, o: seen.append(o.hidden.size(1))
    )
    for layer in model.layers:
        layer.model.register_forward_pre_hook(lambda m, a: widths.append(a[0].size(1)))
    state = model(TransformerEncoderLayerState(torch.randn(2, 4, 4)))
    assert seen == [6, 6, 8, 8]
    assert widths == [3] * 4
    state.hidden.sum().backward()
    assert model.compressor.scorer.weight_params.grad.norm() > 0


@pytest.mark.parametrize(
    "kind", [SoftSlotCompressionConfig, SoftClusterCompressionConfig]
)
@pytest.mark.parametrize("decoder", [None, DecoderOptions.CROSS_ATTENTION])
def test_full_logical_sequence_and_constant_slot_width(kind, decoder):
    stack = scheduled_stack(3, first=2, budget=30, fixed_count=15)
    stack.layer_config.sequence_expansion_config.max_new_tokens = 15
    stack.compression_config = kind(
        max_slots=32,
        decoder_option=decoder,
        scorer_config=LinearLayerConfig(bias_flag=True),
    )
    attention = stack.layer_config.layer_model_config.attention_config
    attention.target_sequence_length = attention.source_sequence_length = 50
    model = stack.build()
    with Compression.capture_lengths() as sizes:
        result = model(TransformerEncoderLayerState(torch.randn(1, 20, 4)))
    assert sizes == [(20, 32, 20), (35, 32, 35), (50, 32, 50)]
    assert result.generated_indices.tolist() == [list(range(20, 50))]
    result.hidden[:, 20:].square().mean().backward()
    assert model.sequence_expansion.new_position_vector.grad.norm() > 0


def test_budget_persists_on_reentry_and_never_resets():
    policy = ExpansionPolicy(owner=ExpansionOwner.LAYER, budget=20, fixed_count=5)
    module = expansion_config(
        max_new_tokens=5, positional_embedding_config=None, policy=policy
    ).build()
    state = TransformerEncoderLayerState(torch.randn(2, 50, 4))
    for event in range(1, 4):
        module.grow(state, event)
    replace(module.cfg, policy=replace(policy, fixed_count=3)).build().grow(state, 4)
    assert state.spent.tolist() == [18, 18]
    module.grow(state, 1)
    assert state.sequence_expansions[-1].selected_counts.tolist() == [2, 2]
    assert state.remaining_capacity(policy, 5).tolist() == [0, 0]
    module.grow(state, 2)
    assert state.hidden.size(1) == 70
    assert state.expansion_events[-1][-1] == "exhausted"


def test_disabled_and_legacy_rng_and_weights():
    configured = scheduled_stack(2, owner=ExpansionOwner.DISABLED)
    torch.manual_seed(8)
    disabled = configured.build()
    configured.layer_config.sequence_expansion_config = None
    torch.manual_seed(8)
    plain = configured.build()
    torch.testing.assert_close(
        disabled.state_dict(), plain.state_dict(), atol=0, rtol=0
    )
    x = torch.randn(2, 3, 4)
    torch.testing.assert_close(
        disabled(TransformerEncoderLayerState(x)).hidden,
        plain(TransformerEncoderLayerState(x)).hidden,
        atol=0,
        rtol=0,
    )


@pytest.mark.parametrize("block_size", [1, 2, 4])
def test_depth_attention_does_not_average_in_unborn_history(block_size):
    residual = AttentionResidualConfig(
        residual_dim=4, block_size=block_size, rms_norm_epsilon=1e-6
    ).build()
    source = torch.randn(2, 2, 4, requires_grad=True)
    state = residual.new_state(source)
    for _ in range(3):
        residual(source, source, residual_state=state)
    state.align_layout(
        torch.tensor([[False, False], [False, True]]),
        torch.tensor([[False, False, False], [False, False, True]]),
    )
    current = torch.ones(2, 3, 4, requires_grad=True)
    mixed = residual(current, current, residual_state=state)
    assert mixed[1, 2].count_nonzero() == 0
    torch.testing.assert_close(mixed[[0, 1], [2, 1]], torch.ones(2, 4))
    mixed[[0, 1], [2, 1]].sum().backward()
    assert source.grad.count_nonzero() == 0
    assert current.grad.sum() == 8


@pytest.mark.parametrize("placement", ["layer", "entry", "after"])
def test_recurrent_round_trip_and_recomputation(placement):
    cfg = recurrent_expansion_config("standard", max_new_tokens=2)
    cfg.no_gradient_transition_count = 0
    cfg.initial_iterations = cfg.max_steps = 3
    cfg.reinject_original_hidden_flag = True
    cfg.compression_config = compressor()
    cfg.residual_config = AttentionResidualConfig(block_size=2, rms_norm_epsilon=1.0e-6)
    cfg.block_config.layer_config.sequence_expansion_config.policy = ExpansionPolicy(
        owner=ExpansionOwner.LAYER
        if placement == "layer"
        else ExpansionOwner.RECURRENT,
        on_entry=placement == "entry",
        budget=4,
        fixed_count=2,
    )
    model = cfg.build().eval()
    x = torch.randn(2, 5, 4, requires_grad=True)
    padding = torch.tensor(
        [[False, False, False, False, False], [False, True, False, True, False]]
    )
    state = model(TransformerEncoderLayerState(x, key_padding_mask=padding))
    expected = (
        [1, 1] if placement == "layer" else [1] if placement == "entry" else [1, 2]
    )
    assert [r.event for r in state.sequence_expansions] == expected
    assert state.generated_counts.tolist() == [2 * len(expected)] * 2
    restored = cfg.build().eval()
    restored.load_state_dict(model.state_dict(), strict=True)

    def run(input):
        return restored(
            TransformerEncoderLayerState(input, key_padding_mask=padding)
        ).hidden

    actual = checkpoint(run, x, use_reentrant=False)
    torch.testing.assert_close(actual, state.hidden)
    probe = torch.randn_like(actual)
    torch.testing.assert_close(
        torch.autograd.grad(actual, x, probe),
        torch.autograd.grad(state.hidden, x, probe),
    )


def test_truncated_early_growth_is_rejected():
    cfg = recurrent_expansion_config("tiny")
    cfg.initial_iterations = cfg.answer_update_count = 10
    cfg.block_config.layer_config.sequence_expansion_config.policy = ExpansionPolicy(
        owner=ExpansionOwner.RECURRENT, cutoff=5
    )
    with pytest.raises(ValueError, match="no_gradient_transition_count"):
        cfg.build()


def test_mixed_stop_is_persistent_and_distinct_from_skips():
    policy = ExpansionPolicy(
        owner=ExpansionOwner.LAYER, skip=1, allow_stop=True, budget=3
    )
    module = (
        expansion_config(
            max_new_tokens=2, policy=policy, positional_embedding_config=None
        )
        .build()
        .eval()
    )
    x = torch.randn(2, 4, 4)
    state = TransformerEncoderLayerState(
        x,
        key_padding_mask=torch.tensor(
            [[False, True, False, True], [False, False, False, True]]
        ),
    )
    scores = iter(
        [
            torch.tensor([[2.0, 0.0, 0.0], [0.0, 0.0, 2.0]]),
            torch.tensor([[0.0, 2.0, 0.0], [0.0, 0.0, 2.0]]),
        ]
    )
    with module.count_predictor.register_forward_hook(lambda m, a, o: next(scores)):
        for event in range(1, 6):
            module.grow(state, event)
    assert state.stopped.tolist() == [True, False]
    assert state.original_indices.tolist() == [[0, -1, 1, -1], [0, 1, 2, -1]]
    assert state.generated_indices.tolist() == [[-1, -1, -1], [3, 4, 5]]
    assert [s for _, _, s in state.expansion_events] == [
        "expanded",
        "skipped",
        "expanded",
        "skipped",
        "exhausted",
    ]
    assert state.sequence_expansions[1].capacity.tolist() == [0, 1]
    torch.testing.assert_close(
        state.gather_input_tokens(state.hidden)[0, [0, 2]], x[0, [0, 2]]
    )


@pytest.mark.parametrize("owner", [ExpansionOwner.RECURRENT, ExpansionOwner.LAYER])
def test_inner_thinking_selection_preserves_global_ledger(owner):
    cfg = recurrent_expansion_config("inner_thinking", max_new_tokens=2)
    cfg.no_gradient_transition_count = 0
    cfg.initial_iterations = cfg.max_steps = 3
    cfg.block_config.layer_config.sequence_expansion_config.policy = ExpansionPolicy(
        owner=owner, budget=3, fixed_count=2
    )
    model = cfg.build()
    state = model(TransformerEncoderLayerState(torch.randn(2, 4, 4)))
    assert state.generated_indices.tolist() == [[4, 5, 6], [4, 5, 6]]
    assert state.sequence_expansions[-1].position_ids.tolist() == [[6], [6]]
    assert state.expansion_events[-1][-1] == "exhausted"
    state.hidden.square().mean().backward()


@pytest.mark.parametrize(
    "controller,entry", [("halting", True), ("memory", False), ("gate", False)]
)
def test_recurrent_controllers(controller, entry):
    from unit.test_sequence_expansion import _controller_config

    cfg = recurrent_expansion_config("standard", max_new_tokens=2)
    cfg.no_gradient_transition_count = 0
    cfg.initial_iterations = cfg.max_steps = 3
    cfg.block_config.layer_config.sequence_expansion_config.policy = ExpansionPolicy(
        owner=ExpansionOwner.RECURRENT, on_entry=entry, budget=2, fixed_count=2
    )
    setattr(cfg, controller + "_config", _controller_config(controller))
    model = cfg.build()
    result = model(
        TransformerEncoderLayerState(torch.randn(2, 5, 4, requires_grad=True))
    )
    assert result.hidden.size(1) == 7
    result.hidden.square().mean().backward()
    assert model.step.sequence_expansion.new_position_vector.grad.norm() > 0


@pytest.mark.parametrize("which", ["tiny", "hierarchical"])
def test_layer_growth_on_fast_updates_keeps_outer_depth_history(which):
    cfg = recurrent_expansion_config(which, max_new_tokens=2)
    cfg.initial_iterations = 3
    setattr(cfg, "answer_update_count" if which == "tiny" else "high_cycles", 3)
    cfg.no_gradient_transition_count = 0
    cfg.compression_config = compressor()
    cfg.residual_config = AttentionResidualConfig(block_size=2, rms_norm_epsilon=1e-6)
    stack = cfg.high_block_config if which == "hierarchical" else cfg.block_config
    stack.layer_config.sequence_expansion_config.policy = ExpansionPolicy(
        owner=ExpansionOwner.LAYER, fixed_count=2, budget=5
    )
    model = cfg.build()
    inputs = torch.randn(2, 4, 4, requires_grad=True)
    state = model(TransformerEncoderLayerState(inputs))
    assert state.generated_counts.tolist() == [5, 5]
    assert [r.event for r in state.sequence_expansions] == [1, 1, 1]
    state.hidden.square().mean().backward()
    assert inputs.grad.isfinite().all() and inputs.grad.norm() > 0


@pytest.mark.parametrize(
    "extra",
    [
        {"event": 0},
        {"capacity": torch.tensor([2])},
        {"spent": torch.tensor([-2, 0])},
        {"capacity": torch.tensor([1.0, 1.0])},
        {"explore": "yes"},
    ],
)
def test_direct_scheduled_calls_validate_event_and_per_example_limits(extra):
    module = (
        scheduled_stack(layers=1, fixed_count=2, budget=3).build().sequence_expansion
    )
    with pytest.raises((ValueError, TypeError)):
        module(torch.randn(2, 3, 4), **extra)


@pytest.mark.parametrize("outer", [False, True])
def test_layer_compressor_restores_ragged_positions_and_masks_padding(outer):
    stack = scheduled_stack(2, fixed_count=2, budget=3)
    stack.layer_config.compression_config = replace(compressor(), max_slots=7)
    if outer:
        stack.compression_config = replace(compressor(), max_slots=9)
    model = stack.build().eval()
    x = torch.randn(2, 4, 4, requires_grad=True)
    mask = torch.tensor([[False, True, False, True], [False, False, False, False]])
    with Compression.capture_lengths() as sizes:
        state = model(TransformerEncoderLayerState(x, key_padding_mask=mask))
    assert state.generated_indices.tolist() == [[2, 3, 4], [4, 5, 6]]
    assert (4, 9 if outer else 7, 4) in sizes
    assert (7, 9 if outer else 7, 7) in sizes
    if outer:
        assert (9, 7, 9) in sizes
    state.gather_generated_tokens(state.hidden).square().sum().backward()
    assert x.grad[mask].count_nonzero() == 0
    assert x.grad[~mask].norm() > 0
    for layer in model.layers:
        assert layer.compressor.scorer.weight_params.grad.norm() > 0
