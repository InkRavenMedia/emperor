"""Continuous causal feedback, immutable prompt positions and final answer pass."""

from dataclasses import dataclass, replace

import pytest
import torch

from emperor.attention import AttentionLayerState
from emperor.layers import (
    AppendOnlyThoughtLayerState,
    AppendOnlyThoughtRecurrentConfig,
    AttentionResidualConfig,
    LayerNormPositionOptions,
    LayerState,
    NormalizationOptions,
)
from emperor.transformer import TransformerDecoderLayerState
from model_runtime.runs.checkpoints import (
    InvalidCheckpointContinuation,
    _strict_preload_model_state,
)
from support.hierarchical_decoding import decoder_config
from support.hierarchical_embedding import adaptive_stack, moe_config
from support.layers import linear_stack_config
from support.recurrent import (
    FailingStochasticStateBlockConfig,
    RecordingBlock,
    RecordingBlockConfig,
)


@dataclass
class _SumConfig(RecordingBlockConfig):
    batch_first_flag: bool = True

    def _registry_owner(self):
        return _SumBlock


class _SumBlock(RecordingBlock):
    requires_sequence_input = True

    def forward(self, state):
        result = super().forward(state)
        return replace(
            result, hidden=result.hidden.cumsum(1 if self.cfg.batch_first_flag else 0)
        )


def _config(width=1, **changes):
    return replace(
        AppendOnlyThoughtRecurrentConfig(
            input_dim=width,
            output_dim=width,
            block_config=_SumConfig(),
            initial_iterations=2,
            max_steps=2,
            iteration_increment=1,
            forward_calls_before_iteration_increment=1,
            initialization_standard_deviation=0.0,
            recurrent_normalization=NormalizationOptions.RMS_NORM,
            recurrent_layer_norm_position=LayerNormPositionOptions.DISABLED,
        ),
        **changes,
    )


@pytest.mark.parametrize(
    "pause,tracked,derivative", [(False, 2, 4), (False, 1, 2), (True, 2, 1)]
)
def test_end_marker_after_two_continuous_positions_and_every_visible_prefix(
    pause, tracked, derivative
):
    model = (
        _config(constant_pause_flag=pause, gradient_transition_count=tracked)
        .build()
        .double()
    )
    x = torch.tensor([[[1.0], [2.0]]], dtype=torch.double, requires_grad=True)
    seed = x.new_tensor(2.0, requires_grad=True)
    result = model(AppendOnlyThoughtLayerState(x, loss=seed))
    t1, t2 = (0, 0) if pause else (3, 6)
    calls = [call.hidden.flatten().tolist() for call in model.block_model.calls]
    assert calls == [
        [1, 0],
        [1, 2, 0],
        [1, 0, t1 / 3],
        [1, 2, 0, t1],
        [1, 0, t1 / 3, t2 / 3, 0],
        [1, 2, 0, t1, t2, 0],
    ]
    assert result.thoughts[0, 1, :, 0].tolist() == [t1, t2]
    assert result.hidden.flatten().tolist() == ([1, 3] if pause else [4, 12])
    assert model.block_model.grad_modes == [tracked == 2] * 2 + [True] * 4
    torch.testing.assert_close(x, x.new_tensor([[[1.0], [2.0]]]))
    torch.testing.assert_close(
        torch.autograd.grad(result.hidden[0, -1], x)[0], torch.full_like(x, derivative)
    )
    assert result.loss.item() == 3.5
    assert torch.autograd.grad(result.loss, seed)[0].item() == 1


@pytest.mark.parametrize("batch_first", [True, False])
def test_variable_left_right_internal_and_empty_padding_are_causal(batch_first):
    model = (
        _config(block_config=_SumConfig(batch_first_flag=batch_first))
        .build()
        .double()
        .eval()
    )
    axis = 0 if batch_first else 1
    x = (
        torch.tensor(
            [[800, 1, 2, 900], [3, 700, 4, 5], [6, 7, 8, 9]], dtype=torch.double
        )
        .unsqueeze(-1)
        .requires_grad_()
    )
    mask = torch.tensor(
        [[True, False, False, True], [False, True, False, False], [True] * 4]
    )
    state = AppendOnlyThoughtLayerState(x.movedim(0, axis), key_padding_mask=mask)
    output = model(state)
    assert output.key_padding_mask is mask
    expected = x.new_tensor([[0, 4, 12, 0], [12, 0, 28, 48], [0, 0, 0, 0]])
    torch.testing.assert_close(output.hidden.movedim(axis, 0).squeeze(-1), expected)
    torch.testing.assert_close(output.thoughts[..., 0, 0], expected / 4)
    torch.testing.assert_close(output.thoughts[..., 1, 0], expected / 2)
    gradient = torch.autograd.grad(output.hidden.movedim(axis, 0)[1, 2], x)[0].squeeze(
        -1
    )
    assert gradient.tolist() == [[0] * 4, [4, 0, 4, 0], [0] * 4]
    for call in model.block_model.calls:
        n = call.hidden.size(1 - axis)
        assert torch.equal(
            call.target_attention_mask, torch.ones(n, n, dtype=torch.bool).triu(1)
        )
        assert call.target_key_padding_mask.shape == (3, n)
        assert not call.target_key_padding_mask[:, 0].any()


def test_borrowed_embedding_uses_each_valid_length_and_normalizes_feedback_once():
    model = _config(use_package_embedding_flag=True).build().double().eval()
    x = torch.tensor([[[1.0], [2.0]], [[99.0], [3.0]]], dtype=torch.double)
    padding = torch.tensor([[False, False], [True, False]])
    positions = []
    normalized = []
    scale = torch.tensor(2.0, dtype=torch.double, requires_grad=True)

    def embed(values, ids):
        positions.append(ids.tolist())
        return values + ids.unsqueeze(-1)

    def normalize(values):
        normalized.append(values)
        return scale * values

    with pytest.raises(ValueError, match="bind_embedding"):
        model(AppendOnlyThoughtLayerState(x))
    saved = set(model.state_dict())
    with model.step.bind_embedding(embed, normalize):
        result = model(AppendOnlyThoughtLayerState(x, key_padding_mask=padding))
    assert set(model.state_dict()) == saved
    # Row ends have lengths two and one. Earlier embeddings remain fixed.
    assert [ids[0][1] for ids in positions] == [2, 3, 4, 5]
    assert [ids[1][1] for ids in positions] == [1, 2, 3, 4]
    assert len(normalized) == 2
    assert result.thoughts[:, 1, :, 0].tolist() == [[10, 36], [8, 28]]
    assert result.hidden[:, 1, 0].tolist() == [63, 49]
    assert model.block_model.calls[-1].hidden[0, :, 0].tolist() == [1, 2, 2, 13, 40, 5]
    assert torch.autograd.grad(result.hidden[0, 1, 0], scale)[0].item() == 33
    with pytest.raises(ValueError, match="bind_embedding"):
        model(AppendOnlyThoughtLayerState(x))


def test_actual_decoder_matches_each_independently_trimmed_prompt_and_valid_gradients():
    torch.manual_seed(745)
    block = decoder_config(dim=8, max_bytes=8).decoder_config.decoder_stack_config
    model = (
        _config(width=8, block_config=block, initialization_standard_deviation=0.1)
        .build()
        .eval()
    )
    x = torch.randn(2, 4, 8, requires_grad=True)
    mask = torch.tensor([[False, True, False, False], [True, False, True, True]])
    state = TransformerDecoderLayerState(
        x, target_key_padding_mask=mask, causal_prefix_flag=True
    )
    calls = []
    with model.block_model.register_forward_pre_hook(
        lambda m, i: calls.append(i[0].hidden.size(1))
    ):
        y = model(state).hidden
    assert calls == [2, 3, 4, 5, 3, 4, 5, 6, 5, 6, 7, 8]
    assert y[mask].count_nonzero() == 0
    for row in range(2):
        for endpoint in (~mask[row]).nonzero().flatten().tolist():
            prompt = x[row, : endpoint + 1][~mask[row, : endpoint + 1]]
            ref = model(TransformerDecoderLayerState(prompt.unsqueeze(0))).hidden[0, -1]
            torch.testing.assert_close(y[row, endpoint], ref)
    y[0, 2, 0].backward()
    assert x.grad[0, 0].abs().sum() > 0
    assert x.grad[0, 3].count_nonzero() == 0 and x.grad[1].count_nonzero() == 0
    assert x.grad[mask].count_nonzero() == 0
    assert model.step.begin_marker.grad.abs().sum() > 0
    assert model.step.end_marker.grad.abs().sum() > 0
    assert any(
        p.grad is not None and p.grad.abs().sum() > 0
        for p in model.block_model.parameters()
    )


def test_custom_prefix_processor_sees_only_private_masks_and_no_caller_context():
    from emperor.layers import CausalPrefixLayerState

    model = _config().build().eval()
    x = torch.tensor([[[7.0], [1.0], [2.0]]])
    padding = torch.tensor([[True, False, False]])
    triangle = torch.ones(3, 3, dtype=torch.bool).triu(1)
    controller = object()
    caller = TransformerDecoderLayerState(
        x,
        loss=x.new_tensor(7.0),
        target_key_padding_mask=padding,
        target_attention_mask=triangle,
        controller_state=controller,
        causal_prefix_flag=True,
    )
    result = model(caller)
    assert result is caller and result.controller_state is controller
    assert result.target_key_padding_mask is padding
    assert result.target_attention_mask is triangle
    assert result.loss.item() == 7.0 + 9 * 0.25
    torch.testing.assert_close(result.hidden, x.new_tensor([[[0.0], [4.0], [12.0]]]))
    calls = model.block_model.calls
    assert len(calls) == 9
    for call in calls:
        assert type(call) is CausalPrefixLayerState and call.causal_prefix_flag
        assert not hasattr(call, "controller_state") and not hasattr(
            call, "encoder_output"
        )
        assert call.loss is None
        length = call.hidden.size(1)
        assert torch.equal(
            call.target_attention_mask,
            torch.ones(length, length, dtype=torch.bool).triu(1),
        )
        assert call.target_key_padding_mask.tolist() == [
            [False] * (length - 1) + [True]
        ]


def _explicit_mask_decoder():
    block = decoder_config(dim=8, max_bytes=8).decoder_config.decoder_stack_config
    # Neither mask can be supplied implicitly by this processor.
    attention = block.layer_config.layer_model_config.self_attention_config
    attention.causal_attention_mask_flag = False
    return replace(block, num_layers=2)


def test_causal_prefix_state_matches_native_decoder_and_preserves_its_mask_contract():
    from emperor.layers import CausalPrefixLayerState

    torch.manual_seed(297)
    decoder = _explicit_mask_decoder().build().eval()
    x = torch.randn(1, 4, 8, requires_grad=True)
    triangle = torch.ones(4, 4, dtype=torch.bool).triu(1)
    padding = torch.tensor([[False, True, False, False]])
    seed = x.new_tensor(3.0, requires_grad=True)
    state = CausalPrefixLayerState(
        x, loss=seed, target_attention_mask=triangle, target_key_padding_mask=padding
    )
    result = decoder(state)
    assert result is state and result.causal_prefix_flag
    assert result.target_key_padding_mask is padding
    assert result.target_attention_mask is triangle
    native = decoder(
        TransformerDecoderLayerState(
            x,
            loss=seed,
            target_attention_mask=triangle,
            target_key_padding_mask=padding,
        )
    )
    torch.testing.assert_close(result.hidden, native.hidden)
    torch.testing.assert_close(result.loss, native.loss)
    assert torch.autograd.grad(result.loss, seed)[0].item() == 1
    changed = x.detach().clone()
    changed[:, [1, 3]] *= -11
    revised = decoder(
        CausalPrefixLayerState(
            changed, target_attention_mask=triangle, target_key_padding_mask=padding
        )
    )
    torch.testing.assert_close(result.hidden[:, [0, 2]], revised.hidden[:, [0, 2]])
    gradient = torch.autograd.grad(result.hidden[0, 2, 0], x)[0]
    assert gradient[0, 0].abs().sum() > 0
    assert gradient[0, [1, 3]].count_nonzero() == 0


def test_bare_prefix_caller_matches_independently_unrolled_native_decoder():
    torch.manual_seed(726)
    model = (
        _config(
            width=8,
            block_config=_explicit_mask_decoder(),
            initialization_standard_deviation=0.1,
        )
        .build()
        .eval()
    )
    x = torch.randn(1, 3, 8, requires_grad=True)
    source = LayerState(x)
    actual = model(source)
    assert actual is source and type(actual) is LayerState
    assert not hasattr(actual, "target_attention_mask")

    def decode_last(sequence):
        length = sequence.size(1)
        state = TransformerDecoderLayerState(
            sequence,
            target_attention_mask=torch.ones(length, length, dtype=torch.bool).triu(1),
            target_key_padding_mask=torch.zeros(1, length, dtype=torch.bool),
        )
        return model.block_model(state).hidden[:, -1:]

    begin = model.step.begin_marker.view(1, 1, -1)
    end = model.step.end_marker.view(1, 1, -1)
    answers = []
    for length in (1, 2, 3):
        prompt = torch.cat((x[:, :length], begin), dim=1)
        first = decode_last(prompt)
        second = decode_last(torch.cat((prompt, first), dim=1))
        answers.append(decode_last(torch.cat((prompt, first, second, end), dim=1)))
    expected = torch.cat(answers, dim=1)
    torch.testing.assert_close(actual.hidden, expected)
    actual_grad = torch.autograd.grad(actual.hidden[0, 1, 0], x)[0]
    expected_grad = torch.autograd.grad(expected[0, 1, 0], x)[0]
    torch.testing.assert_close(actual_grad, expected_grad)
    assert actual_grad[0, 0].abs().sum() > 0 and not actual_grad[0, 2].any()


@pytest.mark.parametrize(
    "expert,adaptive", [(False, False), (False, True), (True, False), (True, True)]
)
def test_shared_pointwise_stacks_carry_information_and_resume_depth(expert, adaptive):
    torch.manual_seed(188)
    block = (
        moe_config(32, 32, adaptive=adaptive)
        if expert
        else adaptive_stack(32, 32)
        if adaptive
        else linear_stack_config(32)
    )
    template = _config(width=32, block_config=block, max_steps=3)
    model = template.build().eval()
    x = torch.randn(2, 3, 32, requires_grad=True)
    calls = []
    with model.block_model.register_forward_hook(lambda m, i, out: calls.append(id(m))):
        current = model(AppendOnlyThoughtLayerState(x))
    assert calls == [id(model.block_model)] * 9
    assert current.thoughts.shape == (2, 3, 2, 32)
    current.hidden[0, 1].square().sum().backward()
    assert x.grad[0, 0].abs().sum() > 0 and x.grad[0, 2].count_nonzero() == 0
    assert x.grad[1].count_nonzero() == 0
    assert any(
        p.grad is not None and p.grad.abs().sum() > 0
        for p in model.block_model.parameters()
    )
    saved = model.state_dict()
    fresh = template.build().eval()
    _strict_preload_model_state(saved, fresh)
    assert fresh.recurrent_iteration_schedule.active_iterations == 3
    with pytest.raises(InvalidCheckpointContinuation):
        _strict_preload_model_state(
            saved, replace(template, constant_pause_flag=True).build().eval()
        )
    with torch.inference_mode():
        expected = model(AppendOnlyThoughtLayerState(x))
        actual = fresh(AppendOnlyThoughtLayerState(x))
    assert actual.thoughts.shape == (2, 3, 3, 32)
    torch.testing.assert_close(actual.hidden, expected.hidden)
    torch.testing.assert_close(actual.thoughts, expected.thoughts)


def test_failed_final_pass_restores_rng_depth_buffers_and_caller():
    model = _config(
        block_config=FailingStochasticStateBlockConfig(fail_on_transition_step=6),
        max_steps=3,
    ).build()
    x = torch.randn(1, 2, 1)
    original = torch.get_rng_state()
    state = AppendOnlyThoughtLayerState(x)
    with pytest.raises(RuntimeError, match="target transition failed"):
        model(state)
    assert torch.equal(torch.get_rng_state(), original)
    assert model.block_model.transition_step.item() == 0
    assert model.recurrent_iteration_schedule.active_iterations == 2
    assert state.hidden is x and state.thoughts is None


@pytest.mark.parametrize(
    "changes,field",
    [
        ({"max_prefix_tokens": 4}, "max_prefix_tokens"),
        ({"max_prefix_calls": 2}, "max_prefix_calls"),
        ({"max_thought_elements": 1}, "max_thought_elements"),
        ({"constant_pause_flag": 1}, "constant_pause_flag"),
        ({"pointwise_mixing_flag": 1}, "pointwise_mixing_flag"),
        ({"use_package_embedding_flag": 1}, "use_package_embedding_flag"),
        ({"initialization_standard_deviation": float("inf")}, "initialization"),
        (
            {"smooth_iteration_growth_flag": True, "no_gradient_transition_count": 0},
            "smooth",
        ),
        ({"residual_config": AttentionResidualConfig()}, "residual"),
        (
            {"pointwise_mixing_flag": False, "block_config": RecordingBlockConfig()},
            "pointwise",
        ),
    ],
)
def test_config_errors_precede_marker_initialization(changes, field):
    state = torch.get_rng_state()
    with pytest.raises((ValueError, TypeError), match=field):
        _config(**changes).build()
    assert torch.equal(torch.get_rng_state(), state)


@pytest.mark.parametrize(
    "field,limit",
    [("max_prefix_tokens", 6), ("max_prefix_calls", 8), ("max_thought_elements", 11)],
)
def test_runtime_limits_precede_all_processor_calls(field, limit):
    model = _config(**{field: limit}).build()
    with pytest.raises(ValueError, match=field):
        model(AppendOnlyThoughtLayerState(torch.zeros(2, 3, 1)))
    assert not model.block_model.calls


def test_reject_vectors_cross_context_and_irregular_masks():
    model = _config().build()
    with pytest.raises(ValueError, match="rank-three|sequence"):
        model(LayerState(torch.ones(1, 1)))
    x = torch.ones(1, 3, 1)
    with pytest.raises(ValueError, match="cross|encoder"):
        model(TransformerDecoderLayerState(x, encoder_output=x))
    with pytest.raises(ValueError, match="causal"):
        model(AttentionLayerState(x, attention_mask=torch.eye(3, dtype=torch.bool)))
    assert not model.block_model.calls


def test_invalid_or_failed_embedding_binding_is_local_and_reusable():
    x = torch.tensor([[[1.0], [2.0]]])
    direct = _config().build()
    with (
        pytest.raises(ValueError, match="use_package_embedding_flag"),
        direct.step.bind_embedding(lambda values, ids: values),
    ):
        pytest.fail("unrequested external embedding")
    model = _config(use_package_embedding_flag=True).build()
    with model.step.bind_embedding(lambda values, ids: values):
        with model.step.bind_embedding(lambda values, ids: ids):
            with pytest.raises(ValueError, match="embedding"):
                model(AppendOnlyThoughtLayerState(x))
        observed = model(AppendOnlyThoughtLayerState(x))
    torch.testing.assert_close(observed.hidden, 4 * x.cumsum(1))
    with pytest.raises(ValueError, match="bind_embedding"):
        model(AppendOnlyThoughtLayerState(x))


def test_autocast_pointwise_padding_preserves_valid_gradients():
    torch.manual_seed(814)
    model = _config(width=32, block_config=linear_stack_config(32)).build().eval()
    x = torch.randn(2, 3, 32, requires_grad=True)
    mask = torch.tensor([[False, True, False], [True, True, True]])
    with torch.autocast("cpu", dtype=torch.bfloat16):
        out = model(AppendOnlyThoughtLayerState(x, key_padding_mask=mask))
        assert torch.isfinite(out.hidden).all() and torch.isfinite(out.thoughts).all()
        assert out.hidden[mask].count_nonzero() == 0
        assert out.thoughts[mask].count_nonzero() == 0
    out.hidden.float().sum().backward()
    assert x.grad[mask].count_nonzero() == 0 and x.grad[~mask].abs().sum() > 0
