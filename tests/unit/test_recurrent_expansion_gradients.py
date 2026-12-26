"""Reinjection must follow the original, differentiable token stream."""

from dataclasses import replace

import pytest
import torch
import torch.nn.functional as F

from emperor.transformer import TransformerEncoderLayerState
from unit.test_sequence_expansion import recurrent_expansion_config


@pytest.mark.parametrize("variant", ["hierarchical", "tiny", "standard"])
@pytest.mark.parametrize("progress", [0, 4])
@pytest.mark.parametrize("full_gradient", [False, True])
def test_reinjection_tracks_original_tokens_across_expanding_prefix(
    variant, progress, full_gradient
):
    torch.manual_seed(12)
    cfg = recurrent_expansion_config(variant)
    if variant == "hierarchical":
        cfg.high_cycles = 3
    elif variant == "tiny":
        cfg.answer_update_count = 3
    else:
        cfg.max_steps = 3
        cfg.reinject_original_hidden_flag = True
    cfg.initial_iterations = 2
    cfg.forward_calls_before_iteration_increment = 4
    cfg.smooth_iteration_growth_flag = True
    if full_gradient:
        cfg.no_gradient_transition_count = 0
    else:
        cfg.gradient_transition_count = 1 if variant == "standard" else 2
    model = cfg.build()
    model.recurrent_iteration_schedule.forward_call_progress.fill_(progress)
    padding = torch.tensor([[False, True, False], [False, False, False]])
    hidden = torch.randn(2, 3, 4, requires_grad=True)
    probe = torch.randn_like(hidden)

    def run(x):
        state = TransformerEncoderLayerState(x, key_padding_mask=padding)
        return model(state)

    tracked = []

    def inspect_prefix(module, args):
        state, track, *_ = args
        if not track:
            assert not torch.is_grad_enabled()
        if track and not full_gradient:
            if not tracked and state.transition_index == (
                1 if variant == "standard" else 2
            ):
                assert not state.output_hidden.requires_grad
                assert not any(
                    item.count_logits.requires_grad
                    for item in state.context_state.sequence_expansions
                )
            tracked.append(state.transition_index)

    with model.step.register_forward_pre_hook(inspect_prefix):
        output = run(hidden)
    gradient = torch.autograd.grad(
        (output.hidden[:, :3] * probe).sum(), hidden, allow_unused=True
    )[0]
    assert gradient is not None
    assert gradient[~padding].norm() > 0
    assert gradient[padding].count_nonzero() == 0
    if not full_gradient:
        assert tracked

    # Independent reference for this fixture. Every expansion compacts valid
    # input positions in order and appends exactly one position per example.
    reference = hidden.detach().clone().requires_grad_()

    def reinject(module, args):
        state, *rest = args
        if not state.transition_index:
            return
        length = state.context_state.hidden.size(1)
        fixed = torch.stack(
            [
                F.pad(reference[0, [0, 2]], (0, 0, 0, length - 2)),
                F.pad(reference[1], (0, 0, 0, length - 3)),
            ]
        )
        torch.testing.assert_close(state.fixed_input, fixed)
        return (replace(state, fixed_input=fixed), *rest)

    model.recurrent_iteration_schedule.forward_call_progress.fill_(progress)
    with model.step.register_forward_pre_hook(reinject):
        expected = run(reference)
    reference_gradient = torch.autograd.grad(
        (expected.hidden[:, :3] * probe).sum(), reference
    )[0]
    torch.testing.assert_close(output.hidden, expected.hidden, atol=0, rtol=0)
    torch.testing.assert_close(gradient, reference_gradient)
    torch.testing.assert_close(output.key_padding_mask, expected.key_padding_mask)
    model.recurrent_iteration_schedule.forward_call_progress.fill_(progress)
    with torch.no_grad():
        untracked = run(hidden)
    assert not untracked.hidden.requires_grad
    torch.testing.assert_close(output.hidden, untracked.hidden)
