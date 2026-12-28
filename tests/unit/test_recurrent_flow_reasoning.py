"""Controlled clocks, categorical decoding, supervision boundaries and package bindings."""

from copy import deepcopy
from dataclasses import replace

import pytest
import torch

from emperor.experiments import FlowReasoningObjective
from emperor.layers import (
    FlowReasoningLayerState,
    FlowReasoningRecurrentConfig,
    LayerNormPositionOptions,
    NormalizationOptions,
)
from emperor.linears import LinearLayerConfig
from model_runtime.runs.checkpoints import (
    InvalidCheckpointContinuation,
    _strict_preload_model_state,
)
from models._projection_model import default_adaptive_projection
from support.layers import linear_stack_config
from support.recurrent import FailingStochasticStateBlockConfig, RecordingBlockConfig


def _config(**kwargs):
    return replace(
        FlowReasoningRecurrentConfig(
            input_dim=2,
            output_dim=2,
            solution_classes=2,
            belief_updates_per_interval=2,
            max_steps=2,
            initial_iterations=2,
            iteration_increment=1,
            forward_calls_before_iteration_increment=1,
            recurrent_layer_norm_position=LayerNormPositionOptions.DISABLED,
            recurrent_normalization=NormalizationOptions.RMS_NORM,
            block_config=RecordingBlockConfig(),
        ),
        **kwargs,
    )


def _project(role, weights, bias=None):
    with torch.no_grad():
        role.model.weight_params.copy_(weights)
        role.model.bias_params.zero_()
        if bias is not None:
            role.model.bias_params.copy_(bias)


def _identity_model(**kwargs):
    model = _config(**kwargs).build().double()
    _project(model.step.field_projection, torch.eye(2))
    _project(model.step.belief_projection, torch.eye(2))
    _project(model.step.time_projection, torch.tensor([[2.0, -2.0]]))
    if model.step.solution_head is not None:
        _project(model.step.solution_head, torch.eye(2))
    return model


def test_two_clocks_clean_class_endpoint_and_caller_loss():
    model = _identity_model()
    p = torch.tensor([[0.25, 0.75]], dtype=torch.double)
    _project(model.step.solution_head, torch.zeros(2, 2), p.log()[0])
    noise = p.new_tensor([[1.0, -1.0]])
    problem = p.new_tensor([[2.0, -3.0]])
    state = FlowReasoningLayerState(problem, loss=p.new_tensor(4), initial_noise=noise)
    fields = []
    with model.step.register_forward_hook(
        lambda _, args, out: fields.append(out.solution_field)
    ):
        result = model(state)
    assert result is state
    middle = p.new_tensor([[0.625, -0.125]])
    torch.testing.assert_close(fields, [middle, p])
    torch.testing.assert_close(result.solution_field, p)
    torch.testing.assert_close(result.solution_probabilities, p)
    assert result.solution_probabilities.argmax(-1).item() == 1
    assert result.loss.item() == 5.0
    expected = [
        problem + noise,
        problem + noise + p,
        problem + middle + p + noise,
        problem + middle + p + noise,
    ]
    assert len(model.block_model.calls) == 4
    for call, wanted in zip(model.block_model.calls, expected, strict=True):
        torch.testing.assert_close(call.hidden, wanted)
    torch.testing.assert_close(result.hidden, expected[-1])
    torch.testing.assert_close(problem, p.new_tensor([[2.0, -3.0]]))
    torch.testing.assert_close(noise, p.new_tensor([[1.0, -1.0]]))


@pytest.mark.parametrize("inner", [1, 2])
def test_carry_revises_belief_before_the_field_moves(inner):
    model = _identity_model(
        max_steps=1, initial_iterations=1, belief_updates_per_interval=inner
    )
    p = torch.tensor([[0.8, 0.2]], dtype=torch.double)
    # First decoder logits are log p, the next are log p reversed.
    weights = torch.stack([(p.flip(-1).log() - p.log())[0] / 0.8, torch.zeros(2)])
    _project(model.step.solution_head, weights, p.log()[0])
    result = model(
        FlowReasoningLayerState(torch.zeros_like(p), initial_noise=torch.zeros_like(p))
    )
    expected = p if inner == 1 else p.flip(-1)
    torch.testing.assert_close(result.solution_field, expected)
    torch.testing.assert_close(result.solution_probabilities, expected)
    assert len(model.block_model.calls) == inner


def test_clues_padding_and_labels_do_not_leak_into_free_sites():
    model = _identity_model().eval()
    problem = torch.zeros(2, 3, 2, dtype=torch.double)
    noise = torch.tensor(
        [[[1.0, 0.5], [0.0, -1.0], [1.0, 1.0]]], dtype=torch.double
    ).repeat(2, 1, 1)
    mask = torch.tensor([[True, False, False], [True, False, False]])
    pad = torch.tensor([[False, False, True], [False, False, True]])
    ids = torch.tensor([[1, 0, -100], [1, 1, 0]])
    state = FlowReasoningLayerState(
        problem,
        initial_noise=noise,
        known_ids=ids,
        known_mask=mask,
        key_padding_mask=pad,
    )
    guesses = []
    with model.step.register_forward_hook(lambda _, args, out: guesses.append(out)):
        out = model(state)
    for step in guesses:
        for tensor in (step.solution_field, step.solution_probabilities):
            torch.testing.assert_close(
                tensor[:, 0], problem.new_tensor([[0, 1], [0, 1]])
            )
            assert tensor[:, 2].count_nonzero() == 0
            torch.testing.assert_close(tensor[0, 1], tensor[1, 1])
    torch.testing.assert_close(out.hidden[:, 2], problem[:, 2])
    assert out.key_padding_mask is pad
    # Change every withheld ID, vary another batch item, and poison only padded input.
    other_ids = ids.clone()
    other_ids[:, 1:] = 99
    other_problem = problem.clone()
    other_problem[1, :, 0] = -9
    other_problem[0, 2] = 123
    other = model(
        FlowReasoningLayerState(
            other_problem,
            initial_noise=noise,
            known_ids=other_ids,
            known_mask=mask,
            key_padding_mask=pad,
        )
    )
    torch.testing.assert_close(
        out.solution_probabilities[0], other.solution_probabilities[0]
    )
    assert not torch.equal(other.solution_field[1, 1], other.solution_field[0, 1])


def test_external_decoder_is_scoped_reused_and_absent_from_checkpoints():
    model = _identity_model(use_package_decoder_flag=True)
    decoder = torch.nn.Linear(2, 2, dtype=torch.double)
    x = torch.tensor([[0.5, 0.3]], dtype=torch.double)
    state = FlowReasoningLayerState(x, initial_noise=torch.zeros_like(x))
    before = tuple(model.state_dict())
    calls = []
    with (
        model.step.bind_solution_decoder(decoder),
        decoder.register_forward_hook(lambda m, i, out: calls.append(out)),
    ):
        output = model(state)
        assert tuple(model.state_dict()) == before
    assert len(calls) == 4 and model.step.solution_head is None
    torch.testing.assert_close(output.solution_probabilities, calls[-1].softmax(-1))
    output.solution_probabilities[0, 0].backward()
    assert decoder.weight.grad.abs().sum() > 0
    with pytest.raises(ValueError, match="decoder"):
        model(FlowReasoningLayerState(x))
    with pytest.raises(ValueError, match="decoder"):
        with model.step.bind_solution_decoder(lambda h: h[..., :1]):
            model(FlowReasoningLayerState(x))
    with pytest.raises(ValueError, match="decoder"):
        model(FlowReasoningLayerState(x))


def test_growth_suffix_clocks_and_label_free_resume():
    model = _identity_model(max_steps=3, gradient_transition_count=1)
    state = torch.ones(2, 2, dtype=torch.double, requires_grad=True)
    noise = torch.zeros_like(state, requires_grad=True)
    output = model(FlowReasoningLayerState(state, initial_noise=noise))
    output.solution_probabilities[0, 0].backward()
    assert model.block_model.grad_modes == [False, False, True, True]
    assert noise.grad is None and state.grad.abs().sum() > 0
    saved = model.state_dict()
    restored = _identity_model(max_steps=3, gradient_transition_count=1)
    _strict_preload_model_state(saved, restored)
    with pytest.raises(InvalidCheckpointContinuation):
        _strict_preload_model_state(
            saved,
            _identity_model(
                max_steps=3, gradient_transition_count=1, belief_updates_per_interval=1
            ),
        )
    next_output = restored(FlowReasoningLayerState(state, initial_noise=noise))
    assert len(restored.block_model.calls) == 6
    torch.testing.assert_close(
        next_output.solution_field,
        model(FlowReasoningLayerState(state, initial_noise=noise)).solution_field,
    )


@pytest.mark.parametrize("adaptive", [False, True])
def test_real_stack_and_custom_role_templates_receive_gradients(adaptive):
    torch.manual_seed(453)
    block = linear_stack_config(32, bias_flag=True)
    if adaptive:
        block.layer_config.layer_model_config = default_adaptive_projection(
            hidden_dim=8, num_layers=2
        )
    template = _config(
        input_dim=32,
        output_dim=32,
        solution_classes=5,
        block_config=block,
        field_projection_config=LinearLayerConfig(bias_flag=False),
        belief_projection_config=linear_stack_config(32, bias_flag=True),
        solution_head_config=block,
    )
    original = deepcopy(template)
    model = template.build().eval()
    assert (
        template == original and model.step.field_projection.model.bias_params is None
    )
    x = torch.randn(2, 4, 32, requires_grad=True)
    hits = []
    with model.block_model.register_forward_hook(lambda *_: hits.append(1)):
        out = model(FlowReasoningLayerState(x))
    assert len(hits) == 4 and out.solution_probabilities.shape == (2, 4, 5)
    torch.testing.assert_close(out.solution_field.sum(-1), torch.ones(2, 4))
    out.solution_probabilities[..., 1].sum().backward()
    for module in (
        model.block_model,
        model.step.field_projection,
        model.step.belief_projection,
        model.step.time_projection,
        model.step.solution_head,
    ):
        assert any(
            p.grad is not None and p.grad.isfinite().all() and p.grad.abs().sum() > 0
            for p in module.parameters()
        )
    assert x.grad.isfinite().all() and x.grad.abs().sum() > 0
    if adaptive:
        bias = model.block_model.layers[0].model.adaptive_behaviour.bias_model
        assert any(
            p.grad is not None and p.grad.abs().sum() > 0 for p in bias.parameters()
        )


def test_fixed_point_forcing_uses_detached_rollout_and_canonical_supervised_input():
    model = _identity_model()
    x = torch.tensor([[1.0, -0.5]], dtype=torch.double, requires_grad=True)
    noise = x.new_tensor([[0.5, -0.25]])
    answers = torch.tensor([1])
    loss = FlowReasoningObjective.fixed_point_forcing(
        model,
        FlowReasoningLayerState(x, initial_noise=noise),
        answers,
        time=0.75,
        start_time=0.25,
        rollout_steps=1,
    )
    y = x.new_tensor([[0.0, 1.0]])
    first_input = x + noise * 0.75 + y * 0.25 + x.new_tensor([[0.5, -0.5]])
    p = first_input.detach().softmax(-1)
    canonical = noise * 0.25 + y * 0.75
    final_input = x + canonical + p + x.new_tensor([[1.5, -1.5]])
    assert model.block_model.grad_modes == [False, True]
    torch.testing.assert_close(model.block_model.calls[0].hidden, first_input)
    torch.testing.assert_close(model.block_model.calls[1].hidden, final_input)
    expected = torch.nn.functional.cross_entropy(final_input, answers)
    torch.testing.assert_close(loss, expected)
    actual_gradient = torch.autograd.grad(loss, x)[0]
    torch.testing.assert_close(actual_gradient, final_input.detach().softmax(-1) - y)
    assert model.recurrent_iteration_schedule.forward_call_progress.item() == 0


def test_failure_restores_noise_buffers_caller_and_depth():
    model = _config(
        max_steps=3,
        block_config=FailingStochasticStateBlockConfig(fail_on_transition_step=3),
    ).build()
    x = torch.randn(2, 2)
    state = FlowReasoningLayerState(x)
    rng = torch.get_rng_state()
    with pytest.raises(RuntimeError, match="target transition failed"):
        model(state)
    assert torch.equal(rng, torch.get_rng_state())
    assert model.block_model.transition_step.item() == 0
    assert model.recurrent_iteration_schedule.active_iterations == 2
    assert state.hidden is x and state.solution_probabilities is None


@pytest.mark.parametrize(
    "options, field",
    [
        ({"solution_classes": 1}, "solution_classes"),
        ({"belief_updates_per_interval": 0}, "belief_updates_per_interval"),
        ({"belief_updates_per_interval": True}, "belief_updates_per_interval"),
        (
            {
                "use_package_decoder_flag": True,
                "solution_head_config": LinearLayerConfig(bias_flag=True),
            },
            "solution_head_config",
        ),
        (
            {"smooth_iteration_growth_flag": True, "no_gradient_transition_count": 0},
            "smooth",
        ),
    ],
)
def test_reject_invalid_settings_before_initialization(options, field):
    rng = torch.get_rng_state()
    with pytest.raises((TypeError, ValueError), match=field):
        _config(**options).build()
    assert torch.equal(rng, torch.get_rng_state())


@pytest.mark.parametrize(
    "settings, message",
    [
        ({"known_ids": torch.zeros(2, dtype=torch.long)}, "known_mask"),
        (
            {
                "known_ids": torch.tensor([0, 2]),
                "known_mask": torch.ones(2, dtype=torch.bool),
            },
            "known_ids",
        ),
        ({"initial_noise": torch.ones(2, 4)}, "initial_noise"),
    ],
)
def test_invalid_inputs_restore_rng_and_caller(settings, message):
    model = _config().build()
    x = torch.zeros(2, 2)
    state = FlowReasoningLayerState(x, **settings)
    rng = torch.get_rng_state()
    with pytest.raises((TypeError, ValueError), match=message):
        model(state)
    assert state.hidden is x and torch.equal(rng, torch.get_rng_state())


def test_attention_padding_matches_a_trimmed_problem_and_preserves_clue_fields():
    from support.hierarchical_embedding import embedding_config

    torch.manual_seed(7)
    block = embedding_config(
        dim=8, max_bytes=4, max_batch=2
    ).encoder_config.encoder_stack_config
    model = (
        _config(input_dim=8, output_dim=8, solution_classes=3, block_config=block)
        .build()
        .eval()
    )
    x = torch.randn(1, 3, 8)
    noise = torch.randn(1, 3, 3)
    pad = torch.tensor([[False, False, True]])
    ids = torch.tensor([[0, -100, -100]])
    known = ids >= 0
    masked = model(
        FlowReasoningLayerState(
            x,
            initial_noise=noise,
            known_ids=ids,
            known_mask=known,
            key_padding_mask=pad,
        )
    )
    trimmed = model(
        FlowReasoningLayerState(
            x[:, :2],
            initial_noise=noise[:, :2],
            known_ids=ids[:, :2],
            known_mask=known[:, :2],
        )
    )
    assert (
        masked.known_ids is ids
        and masked.known_mask is known
        and masked.key_padding_mask is pad
    )
    torch.testing.assert_close(masked.hidden[:, :2], trimmed.hidden)
    torch.testing.assert_close(masked.solution_field[:, :2], trimmed.solution_field)
    assert masked.solution_field[:, 2].count_nonzero() == 0


def test_precision_accumulation_and_ignored_targets():
    model = _config().build().bfloat16()
    state = FlowReasoningLayerState(torch.rand(2, 4, 2, dtype=torch.bfloat16))
    output = model(state)
    assert output.hidden.dtype == torch.bfloat16
    assert output.solution_field.dtype == torch.float32
    torch.testing.assert_close(output.solution_field.sum(-1), torch.ones(2, 4))
    with pytest.raises(ValueError, match="free answer"):
        FlowReasoningObjective.fixed_point_forcing(
            model, state, torch.full((2, 4), -100), time=0.75
        )


def test_denoiser_and_class_field_budgets_are_validated_before_allocation():
    with pytest.raises(ValueError, match="max_denoiser_calls"):
        _config(max_denoiser_calls=3).build()
    with pytest.raises(ValueError, match="max_solution_elements"):
        _config(max_solution_elements=8, solution_classes=10**9).build()
    model = _config(max_solution_elements=8).build()
    with pytest.raises(ValueError, match="max_solution_elements"):
        model(FlowReasoningLayerState(torch.zeros(3, 2, 2)))
