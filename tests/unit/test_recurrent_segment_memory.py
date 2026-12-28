"""Recurrent memory scans with distinguishable read, content and write slots."""

from copy import deepcopy
from dataclasses import dataclass, replace

import pytest
import torch

from emperor.attention import AttentionLayerState, MixerAttentionConfig
from emperor.layers import (
    LayerNormPositionOptions,
    LayerState,
    NormalizationOptions,
    RecurrentCompressionConfig,
    SegmentMemoryRecurrentConfig,
)
from emperor.transformer import (
    TransformerDecoderLayerState,
    TransformerEncoderLayerState,
)
from support.hierarchical_decoding import decoder_config
from support.hierarchical_embedding import adaptive_stack, embedding_config, moe_config
from support.layers import _set_affine_parameters, linear_stack_config
from support.recurrent import (
    FailingStochasticStateBlockConfig,
    RecordingBlock,
    RecordingBlockConfig,
)


@dataclass
class _PrefixConfig(RecordingBlockConfig):
    batch_first_flag: bool = True
    clear_write_flag: bool = False

    def _registry_owner(self):
        return _PrefixBlock


class _PrefixBlock(RecordingBlock):
    requires_sequence_input = True

    def forward(self, state):
        state = super().forward(state)
        axis = 1 if self.cfg.batch_first_flag else 0
        data = state.hidden.movedim(axis, 1)
        total = data.cumsum(1)
        if self.cfg.clear_write_flag:
            total = torch.cat((total[:, :-1], torch.zeros_like(total[:, -1:])), dim=1)
        return replace(state, hidden=total.movedim(1, axis))


def _config(width=1, scans=1, **options):
    return replace(
        SegmentMemoryRecurrentConfig(
            input_dim=width,
            output_dim=width,
            initial_iterations=scans,
            max_steps=scans,
            iteration_increment=1,
            forward_calls_before_iteration_increment=1,
            block_config=_PrefixConfig(),
            segment_length=2,
            memory_slots=1,
            recurrent_layer_norm_position=LayerNormPositionOptions.DISABLED,
            recurrent_normalization=NormalizationOptions.RMS_NORM,
        ),
        **options,
    )


def _zero_memory(**options):
    model = _config(**options).build().double().eval()
    with torch.no_grad():
        model.step.initial_memory.zero_()
    return model


def _sequence(*values):
    return torch.tensor(values, dtype=torch.float64).view(1, -1, 1)


@pytest.mark.parametrize("detached", [False, True])
def test_read_write_trace_partial_tail_marker_and_gradient_boundary(detached):
    model = _zero_memory(detach_memory_flag=detached)
    x = _sequence(2, 3, 7, 9, 11).requires_grad_()
    caller_loss = x.new_tensor(2.0, requires_grad=True)
    result = model(LayerState(x, loss=caller_loss))
    expected_inputs = [
        _sequence(0, 2, 3, 0),
        _sequence(5, 7, 9, 5),
        _sequence(26, 11, 26),
    ]
    calls = model.block_model.calls
    assert len(calls) == 3
    for call, expected in zip(calls, expected_inputs, strict=True):
        torch.testing.assert_close(call.hidden, expected)
    torch.testing.assert_close(result.hidden, _sequence(2, 5, 12, 21, 37))
    torch.testing.assert_close(result.loss, x.new_tensor(2.75))
    assert torch.autograd.grad(result.loss, caller_loss)[0].item() == 1
    grad = torch.autograd.grad(result.hidden[0, -1], x)[0]
    wanted = _sequence(0, 0, 0, 0, 1) if detached else _sequence(2, 2, 1, 1, 1)
    torch.testing.assert_close(grad, wanted)
    torch.testing.assert_close(model(LayerState(x)).hidden, result.hidden)
    without_writes = _zero_memory(block_config=_PrefixConfig(clear_write_flag=True))
    torch.testing.assert_close(
        without_writes(LayerState(x)).hidden, _sequence(2, 5, 7, 16, 11)
    )


def test_multiple_slots_use_the_full_suffix_in_order_and_reach_the_learned_initial_bank():
    model = _config(memory_slots=2).build().double()
    with torch.no_grad():
        model.step.initial_memory.copy_(torch.tensor([[2.0], [3.0]]))
    result = model(LayerState(_sequence(1, 4, 6)))
    first, second = model.block_model.calls
    torch.testing.assert_close(first.hidden, _sequence(2, 3, 1, 4, 2, 3))
    torch.testing.assert_close(second.hidden, _sequence(12, 15, 6, 12, 15))
    torch.testing.assert_close(result.hidden, _sequence(6, 10, 33))
    derivative = torch.autograd.grad(result.hidden[0, -1], model.step.initial_memory)[0]
    torch.testing.assert_close(derivative, result.hidden.new_tensor([[4.0], [3.0]]))


@pytest.mark.parametrize("batch_first", [False, True])
@pytest.mark.parametrize("additive", [False, True])
def test_padded_writers_hold_old_memory_per_row_and_restore_original_mask(
    batch_first, additive
):
    model = _zero_memory(block_config=_PrefixConfig(batch_first_flag=batch_first))
    x = torch.cat((_sequence(2, 3, 2000, 8000, 11), _sequence(1, 6, 2, 9, 888)), dim=0)
    padding = torch.tensor(
        [[False, False, True, True, False], [False, False, False, False, True]]
    )
    if additive:
        padding = torch.zeros_like(padding, dtype=x.dtype).masked_fill(
            padding, -torch.inf
        )
    source = (x if batch_first else x.transpose(0, 1)).requires_grad_()
    state = AttentionLayerState(source, key_padding_mask=padding)
    result = model(state)
    assert result is state and result.key_padding_mask is padding
    outputs = result.hidden if batch_first else result.hidden.transpose(0, 1)
    expected = torch.cat((_sequence(2, 5, 0, 0, 16), _sequence(1, 7, 9, 18, 0)), dim=0)
    torch.testing.assert_close(outputs, expected)
    assert len(model.block_model.calls) == 3
    second = model.block_model.calls[1]
    assert second.key_padding_mask.shape == (2, 4)
    assert second.key_padding_mask[0].bool().tolist() == [False, True, True, False]
    grad = torch.autograd.grad(outputs[0, -1], source)[0]
    grad = grad if batch_first else grad.transpose(0, 1)
    torch.testing.assert_close(grad[0:1], _sequence(1, 1, 0, 0, 1))
    assert grad[1].count_nonzero() == 0


def test_second_scan_cannot_seed_its_first_segment_from_a_later_position():
    model = _zero_memory(scans=2)
    mask = torch.ones(5, 5, dtype=torch.bool).triu(1)
    x = _sequence(2, 3, 7, 9, 11)
    state = model(AttentionLayerState(x, attention_mask=mask))
    assert state.attention_mask is mask
    torch.testing.assert_close(state.hidden, _sequence(2, 7, 19, 40, 84))
    calls = model.block_model.calls
    assert len(calls) == 6
    torch.testing.assert_close(calls[3].hidden, _sequence(0, 2, 5, 0))
    for call, length in zip(calls, [4, 4, 3, 4, 4, 3], strict=True):
        torch.testing.assert_close(
            call.attention_mask, torch.ones(length, length, dtype=torch.bool).triu(1)
        )
    change = x.clone()
    change[0, -1] += 500
    changed = model(AttentionLayerState(change, attention_mask=mask))
    torch.testing.assert_close(changed.hidden[:, :-1], state.hidden[:, :-1])


def test_pointwise_adapter_uses_masked_prefix_means_in_a_decoder_context():
    model = _zero_memory(block_config=linear_stack_config(1))
    _set_affine_parameters(model.block_model, torch.ones(1, 1), None)
    x = _sequence(2, 3, 7).requires_grad_()
    output = model(TransformerDecoderLayerState(x)).hidden
    # First write = 5/4. The next valid content 7 sees only 5/4 and itself.
    torch.testing.assert_close(output, _sequence(3, 14 / 3, 7 + (7 + 5 / 4) / 2))
    last = torch.autograd.grad(output[0, -1], x)[0]
    torch.testing.assert_close(last, _sequence(1 / 8, 1 / 8, 1.5))
    padding = torch.tensor([[False, True, False]])
    masked = model(TransformerDecoderLayerState(x, target_key_padding_mask=padding))
    torch.testing.assert_close(masked.hidden, _sequence(3, 0, 7 + (7 + 2 / 3) / 2))
    unrestricted = model(LayerState(x)).hidden
    torch.testing.assert_close(unrestricted[0, 0, 0], x.new_tensor(2 + 5 / 4))


@pytest.mark.parametrize("processor", ["decoder", "encoder", "mixer"])
def test_real_sequence_model_carries_into_later_content_and_respects_visibility(
    processor,
):
    decoder = processor == "decoder"
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(943)
        if decoder:
            block = decoder_config(
                dim=8, max_bytes=3
            ).decoder_config.decoder_stack_config
        else:
            block = embedding_config(
                dim=8, max_bytes=3
            ).encoder_config.encoder_stack_config
            if processor == "mixer":
                block.layer_config.layer_model_config.attention_config = (
                    MixerAttentionConfig(
                        embedding_dim=8,
                        sequence_length=4,
                        batch_first_flag=True,
                        mixing_model_config=linear_stack_config(4),
                    )
                )
        cfg = _config(width=8, scans=2, block_config=block)
        model = cfg.build().eval()
        x = torch.randn(2, 5, 8, requires_grad=True)
    state = TransformerDecoderLayerState if decoder else TransformerEncoderLayerState
    calls = []
    with model.block_model.register_forward_pre_hook(
        lambda _, args: calls.append(args[0].hidden.size(1))
    ):
        y = model(state(x)).hidden
    assert calls == [4, 4, 3] * 2
    altered = x.detach().clone()
    altered[:, -1, 2] += 17
    variant = model(state(altered)).hidden
    torch.testing.assert_close(y[:, :-1], variant[:, :-1], rtol=0, atol=0)
    if decoder:
        altered = x.detach().clone()
        altered[:, 1, 2] += 17
        torch.testing.assert_close(
            y[:, :1], model(state(altered)).hidden[:, :1], rtol=0, atol=0
        )
    y[0, -1, 3].backward()
    assert x.grad[0, 0].abs().sum() > 0
    assert x.grad[1].count_nonzero() == 0
    assert model.step.initial_memory.grad.abs().sum() > 0
    assert any(
        p.grad is not None and p.grad.abs().sum() > 0
        for p in model.block_model.parameters()
    )


@pytest.mark.parametrize("adaptive", [False, True])
def test_pointwise_stacks_reuse_parameters_and_resume_scan_growth(adaptive):
    block = adaptive_stack(32, 32) if adaptive else linear_stack_config(32)
    template = _config(width=32, scans=3, initial_iterations=2, block_config=block)
    original = deepcopy(template)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(411)
        model = template.build().eval()
        x = torch.randn(5, 2, 32).transpose(0, 1).requires_grad_()
    calls = []
    with model.block_model.register_forward_hook(lambda *_: calls.append(1)):
        y = model(LayerState(x)).hidden
    assert len(calls) == 6 and y.shape == x.shape
    y[:, -1].square().sum().backward()
    assert x.grad[:, 0].isfinite().all() and x.grad[:, 0].abs().sum() > 0
    selected = model.block_model[0].model
    if adaptive:
        selected = selected.adaptive_behaviour.bias_model
    assert any(
        p.grad is not None and p.grad.abs().sum() > 0 for p in selected.parameters()
    )
    assert template == original
    resumed = template.build().eval()
    resumed.load_state_dict(model.state_dict(), strict=True)
    assert resumed.recurrent_iteration_schedule.active_iterations == 3
    torch.testing.assert_close(
        resumed(LayerState(x)).hidden, model(LayerState(x)).hidden
    )


def test_gradient_window_covers_entire_scans_including_segment_losses():
    model = _zero_memory(scans=2, gradient_transition_count=1)
    seed = torch.tensor(1.0, dtype=torch.float64, requires_grad=True)
    result = model(LayerState(_sequence(2, 3, 7), loss=seed))
    assert model.block_model.grad_modes == [False, False, True, True]
    torch.testing.assert_close(result.loss, seed + 1)
    assert torch.autograd.grad(result.loss, seed)[0].item() == 1
    result.hidden.sum().backward()
    assert model.block_model.scale.grad.abs().sum() > 0


@pytest.mark.parametrize("adaptive", [False, True])
def test_pointwise_experts_share_the_same_processor_and_preserve_padding(adaptive):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(501)
        block = moe_config(8, 8, adaptive=adaptive)
        model = _config(width=8, block_config=block).build().eval()
        x = torch.randn(2, 5, 8, requires_grad=True)
    padding = torch.tensor(
        [[False, True, False, False, False], [False, False, False, True, True]]
    )
    result = model(AttentionLayerState(x, key_padding_mask=padding))
    assert result.hidden[padding].count_nonzero() == 0
    result.hidden[0, -1].square().sum().backward()
    assert x.grad[0, 0].abs().sum() > 0
    assert x.grad[padding].count_nonzero() == 0
    assert x.grad[1].count_nonzero() == 0
    assert any(
        p.grad is not None and p.grad.abs().sum() > 0
        for p in model.block_model.parameters()
    )


@pytest.mark.parametrize("branched", [False, True])
def test_smooth_scan_handoff_blends_complete_answers_without_memory_carryover(branched):
    controls = (
        {"gradient_transition_count": 1}
        if branched
        else {"no_gradient_transition_count": 0}
    )
    model = _zero_memory(
        scans=2,
        initial_iterations=1,
        forward_calls_before_iteration_increment=4,
        smooth_iteration_growth_flag=True,
        **controls,
    )
    model.recurrent_iteration_schedule.forward_call_progress.fill_(4)
    x = _sequence(2, 3, 7).requires_grad_()
    result = model(LayerState(x, loss=x.new_tensor(1.25)))
    assert len(model.block_model.calls) == 4
    torch.testing.assert_close(result.hidden, _sequence(2, 6, 15.5))
    torch.testing.assert_close(result.loss, x.new_tensor(2.0))
    last_grad = torch.autograd.grad(result.hidden[0, -1], x)[0]
    wanted = _sequence(0.5, 0.5, 0.5) if branched else _sequence(2, 1.5, 1)
    torch.testing.assert_close(last_grad, wanted)


def test_causal_visibility_rejects_mixer_and_nonrepresentable_masks():
    block = embedding_config(dim=8).encoder_config.encoder_stack_config
    block.layer_config.layer_model_config.attention_config = MixerAttentionConfig(
        embedding_dim=8,
        sequence_length=4,
        batch_first_flag=True,
        mixing_model_config=linear_stack_config(4),
    )
    model = _config(width=8, block_config=block).build().eval()
    x = torch.randn(1, 3, 8)
    with pytest.raises(ValueError, match="causal"):
        model(
            AttentionLayerState(
                x, attention_mask=torch.ones(3, 3, dtype=torch.bool).triu(1)
            )
        )
    with pytest.raises(ValueError, match="mask"):
        model(AttentionLayerState(x, attention_mask=torch.eye(3, dtype=torch.bool)))


def test_undersized_attention_and_expanded_inputs_fail_before_the_first_call():
    block = embedding_config(dim=8, max_bytes=2).encoder_config.encoder_stack_config
    model = _config(width=8, block_config=block).build().eval()
    x = torch.randn(1, 3, 8)
    calls = []
    with model.block_model.register_forward_pre_hook(lambda *_: calls.append(1)):
        with pytest.raises(ValueError, match="sequence_length"):
            model(TransformerEncoderLayerState(x))
        with pytest.raises(ValueError, match="expand"):
            model(TransformerEncoderLayerState(x, sequence_expansions=(object(),)))
    assert not calls


def test_failed_write_restores_rng_buffers_original_state_and_depth():
    model = _config(
        scans=2,
        initial_iterations=1,
        block_config=FailingStochasticStateBlockConfig(fail_on_transition_step=2),
    ).build()
    x = torch.randn(2, 5, 1)
    caller = LayerState(x)
    before = torch.get_rng_state()
    with pytest.raises(RuntimeError, match="target transition failed"):
        model(caller)
    assert caller.hidden is x and caller.loss is None
    assert model.block_model.transition_step.item() == 0
    assert torch.equal(torch.get_rng_state(), before)
    assert model.recurrent_iteration_schedule.active_iterations == 1
    model.block_model.cfg.fail_on_transition_step = None
    assert model(caller).hidden.isfinite().all()
    assert model.recurrent_iteration_schedule.active_iterations == 2


def test_reject_vector_and_excess_segments_before_first_call():
    model = _zero_memory(max_segments=2)
    with pytest.raises(ValueError, match="rank|sequence"):
        model(LayerState(torch.ones(3, 1)))
    with pytest.raises(ValueError, match="max_segments"):
        model(LayerState(_sequence(1, 2, 3, 4, 5)))
    assert not model.block_model.calls


@pytest.mark.parametrize(
    "options, field",
    [
        ({"memory_slots": 0}, "memory_slots"),
        ({"segment_length": True}, "segment_length"),
        ({"memory_slots": 1000000000}, "max_segment_tokens"),
        ({"max_segments": 0}, "max_segments"),
        ({"detach_memory_flag": 1}, "detach_memory_flag"),
        ({"pointwise_mixing_flag": "auto"}, "pointwise_mixing_flag"),
        (
            {"pointwise_mixing_flag": False, "block_config": linear_stack_config(1)},
            "pointwise_mixing_flag",
        ),
        (
            {"compression_config": RecurrentCompressionConfig(max_slots=2)},
            "compression",
        ),
    ],
)
def test_invalid_scan_options_fail_before_memory_allocation(options, field):
    before = torch.get_rng_state()
    with pytest.raises((ValueError, TypeError), match=field):
        _config(**options).build()
    assert torch.equal(before, torch.get_rng_state())
