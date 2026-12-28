"""The complete two-state particle path, hard ancestry and terminal control."""

import math
from copy import deepcopy
from dataclasses import replace

import pytest
import torch

from emperor.layers import (
    AttentionResidualConfig,
    GuidedParticlesLayerState,
    GuidedParticlesRecurrentConfig,
    LayerNormPositionOptions,
    LayerState,
    NormalizationOptions,
    TinyRecursiveModelRecurrentConfig,
)
from emperor.linears import LinearLayerConfig
from model_runtime.runs.checkpoints import (
    InvalidCheckpointContinuation,
    _strict_preload_model_state,
)
from models._projection_model import default_adaptive_projection
from support.layers import linear_stack_config
from support.recurrent import FailingStochasticStateBlockConfig, RecordingBlockConfig


def _config(**options):
    return replace(
        GuidedParticlesRecurrentConfig(
            input_dim=1,
            output_dim=1,
            initial_iterations=2,
            max_steps=2,
            iteration_increment=1,
            forward_calls_before_iteration_increment=1,
            recurrent_normalization=NormalizationOptions.RMS_NORM,
            recurrent_layer_norm_position=LayerNormPositionOptions.DISABLED,
            block_config=RecordingBlockConfig(),
            particle_count=2,
            latent_updates_per_answer=1,
            guide_strength=1.0,
            noise_scale=1.0,
            resampling_threshold=0.9,
            initialization_standard_deviation=0.0,
        ),
        **options,
    )


def _identity(**options):
    model = _config(**options).build().double().eval()
    with torch.no_grad():
        model.step.guide.model.weight_params.fill_(1)
        model.step.guide.model.bias_params.zero_()
    return model


def _fixed_noise(monkeypatch, draws):
    pending = list(draws)

    def sample(like):
        return like.new_tensor(pending.pop(0)).reshape_as(like)

    monkeypatch.setattr(torch, "randn_like", sample)
    return pending


def test_systematic_resampling_copies_both_states_and_refreshes_children(monkeypatch):
    model = _identity()
    q = math.log(3)
    # Each particle draws latent noise then answer noise. At the second site
    # both candidates have the same logit, despite different latent values.
    pending = _fixed_noise(
        monkeypatch,
        [
            [2, 9],
            [q - 2, 1 - 9],
            [5, 11],
            [-q - 5, 1 - 11],
            [0.1, 0],
            [0.3, 0],
            [0.2, 0],
            [-0.6, 0],
        ],
    )
    offsets = []

    def uniform(shape, **kwargs):
        offsets.append(tuple(shape))
        return torch.full(shape, 0.2, **kwargs)

    monkeypatch.setattr(torch, "rand", uniform)
    states = []
    with model.step.register_forward_hook(lambda m, args, out: states.append(out)):
        result = model(GuidedParticlesLayerState(torch.zeros(2, 1, dtype=torch.double)))
    assert not pending and len(offsets) == 1
    assert len(model.block_model.calls) == 8
    first, last = states
    expected = result.hidden.new_tensor
    torch.testing.assert_close(
        first.decision.weights, expected([[0.75, 0.25], [0.5, 0.5]])
    )
    torch.testing.assert_close(first.decision.relative_ess, expected([0.8, 1]))
    assert first.decision.resampled.tolist() == [True, False]
    assert first.decision.ancestors.tolist() == [[0, 0], [0, 1]]
    torch.testing.assert_close(
        first.population.log_weights.exp(), expected([[0.5, 0.5], [0.5, 0.5]])
    )
    torch.testing.assert_close(
        first.population.answers.squeeze(-1), expected([[q, q], [1, 1]])
    )
    torch.testing.assert_close(
        first.population.latents.squeeze(-1), expected([[2, 2], [9, 11]])
    )
    torch.testing.assert_close(
        last.population.latents.squeeze(-1), expected([[q + 2.1, q + 2.2], [10, 12]])
    )
    torch.testing.assert_close(
        last.population.answers.squeeze(-1),
        expected([[2 * q + 2.4, 2 * q + 1.6], [11, 13]]),
    )
    assert not last.decision.resampled.any()
    assert result.decision.winner.tolist() == [0, 1]
    torch.testing.assert_close(result.hidden, expected([[2 * q + 2.4], [13]]))
    previous = first.population.latents[0, 1].clone()
    with torch.no_grad():
        first.population.latents[0, 0].fill_(123)
    torch.testing.assert_close(first.population.latents[0, 1], previous)


@pytest.mark.parametrize("terminal_only, winner", [(False, 0), (True, 1)])
def test_cumulative_guidance_disagrees_with_terminal_scoring(
    monkeypatch, terminal_only, winner
):
    model = _identity(terminal_only_flag=terminal_only, resampling_threshold=0.0)
    with torch.no_grad():
        model.block_model.scale.zero_()
    pending = _fixed_noise(
        monkeypatch, [0, math.log(9), 0, -math.log(9), 0, -math.log(4), 0, math.log(4)]
    )
    state = model(GuidedParticlesLayerState(torch.zeros(1, 1, dtype=torch.double)))
    assert not pending
    weights = [0.2, 0.8] if terminal_only else [0.18 / 0.26, 0.08 / 0.26]
    torch.testing.assert_close(
        state.decision.weights, state.hidden.new_tensor([weights])
    )
    assert state.decision.winner.item() == winner
    assert state.hidden.item() == pytest.approx((2 * winner - 1) * math.log(4))
    assert not state.decision.weights.requires_grad


def test_terminal_winner_is_selected_before_a_possible_tie(monkeypatch):
    model = _identity(max_steps=1, initial_iterations=1, resampling_threshold=1.0)
    pending = _fixed_noise(monkeypatch, [0, -5, 0, 5])
    x = torch.zeros(1, 1, dtype=torch.double)
    before = torch.get_rng_state()
    state = model(GuidedParticlesLayerState(x))
    assert not pending and torch.equal(before, torch.get_rng_state())
    assert state.decision.winner.item() == 1
    assert not state.decision.resampled.item() and state.hidden.item() == 5


@pytest.mark.parametrize("tracked_rounds", [1, 2])
def test_one_particle_zero_noise_matches_trm_with_two_latent_revisions(tracked_rounds):
    # TRM counts individual latent and answer calls, search counts complete rounds.
    model = _identity(
        particle_count=1,
        noise_scale=0.0,
        latent_updates_per_answer=2,
        gradient_transition_count=tracked_rounds,
    )
    trm = (
        TinyRecursiveModelRecurrentConfig(
            input_dim=1,
            output_dim=1,
            initial_iterations=2,
            answer_update_count=2,
            latent_updates_per_answer_update=2,
            gradient_transition_count=3 * tracked_rounds,
            initialization_standard_deviation=0.0,
            iteration_increment=1,
            forward_calls_before_iteration_increment=1,
            block_config=RecordingBlockConfig(),
            recurrent_normalization=NormalizationOptions.RMS_NORM,
            recurrent_layer_norm_position=LayerNormPositionOptions.DISABLED,
        )
        .build()
        .double()
        .eval()
    )
    with torch.no_grad():
        model.step.answer_initial.fill_(0.25)
        model.step.latent_initial.fill_(-0.5)
        trm.answer_initial.copy_(model.step.answer_initial)
        trm.latent_initial.copy_(model.step.latent_initial)
        model.block_model.scale.fill_(0.9)
        trm.block_model.scale.fill_(0.9)
    x = torch.tensor([[2.0], [-1.0]], dtype=torch.double, requires_grad=True)
    ref_x = x.detach().clone().requires_grad_()
    before = torch.get_rng_state()
    actual = model(GuidedParticlesLayerState(x, loss=x.new_tensor(3.0)))
    ref = trm(LayerState(ref_x, loss=x.new_tensor(3.0)))
    assert torch.equal(before, torch.get_rng_state())
    assert len(model.block_model.calls) == len(trm.block_model.calls) == 6
    assert model.block_model.grad_modes == trm.block_model.grad_modes
    torch.testing.assert_close(actual.hidden, ref.hidden)
    torch.testing.assert_close(actual.loss, ref.loss)
    torch.testing.assert_close(actual.decision.weights, torch.ones_like(x))
    torch.testing.assert_close(
        torch.autograd.grad(actual.hidden.sum(), (x, model.block_model.scale)),
        torch.autograd.grad(ref.hidden.sum(), (ref_x, trm.block_model.scale)),
    )


@pytest.mark.parametrize("adaptive", [False, True])
def test_configured_stacks_score_supervision_and_strict_replay(adaptive):
    torch.manual_seed(850)
    block = linear_stack_config(32, bias_flag=True)
    if adaptive:
        block.layer_config.layer_model_config = default_adaptive_projection(
            hidden_dim=8, num_layers=2
        )
    template = _config(
        input_dim=32,
        output_dim=32,
        block_config=block,
        max_steps=3,
        gradient_transition_count=1,
        noise_scale=0.03,
        guide_config=LinearLayerConfig(bias_flag=False),
    )
    original = deepcopy(template)
    model = template.build().eval()
    assert original == template and model.step.guide.model.bias_params is None
    x = torch.randn(2, 3, 32, requires_grad=True)
    loss = torch.tensor(5.0, requires_grad=True)
    calls = []
    with model.block_model.register_forward_hook(
        lambda *_: calls.append(torch.is_grad_enabled())
    ):
        out = model(GuidedParticlesLayerState(x, loss=loss))
    assert calls == [False] * 4 + [True] * 4
    assert torch.autograd.grad(out.loss, loss)[0].item() == 1.0
    out.hidden.square().sum().backward()
    assert x.grad.abs().sum() > 0
    assert any(
        p.grad is not None and p.grad.isfinite().all() and p.grad.abs().sum() > 0
        for p in model.block_model.parameters()
    )
    if adaptive:
        assert any(
            p.grad is not None and p.grad.abs().sum() > 0
            for p in model.block_model.layers[
                0
            ].model.adaptive_behaviour.bias_model.parameters()
        )
    assert all(p.grad is None for p in model.step.guide.parameters())
    logits = out.decision.guide_logits
    assert logits.shape == (2, 2)
    prior = x.grad.clone()
    torch.nn.functional.binary_cross_entropy_with_logits(
        logits, torch.ones_like(logits)
    ).backward()
    assert model.step.guide.model.weight_params.grad.abs().sum() > 0
    torch.testing.assert_close(x.grad, prior)
    saved = model.state_dict()
    fresh = template.build().eval()
    _strict_preload_model_state(saved, fresh)
    assert fresh.recurrent_iteration_schedule.active_iterations == 3
    with pytest.raises(InvalidCheckpointContinuation):
        _strict_preload_model_state(
            saved, replace(template, guide_strength=0.0).build().eval()
        )
    with torch.inference_mode():
        seed = torch.get_rng_state()
        expected = model(GuidedParticlesLayerState(x))
        torch.set_rng_state(seed)
        repeat = fresh(GuidedParticlesLayerState(x))
    torch.testing.assert_close(repeat.hidden, expected.hidden)
    torch.testing.assert_close(repeat.decision.weights, expected.decision.weights)
    assert not repeat.hidden.requires_grad


def test_masked_noncausal_encoder_matches_trimmed_problem_and_skips_empty_logits():
    from support.hierarchical_embedding import embedding_config

    torch.manual_seed(32)
    block = embedding_config(
        dim=8, max_bytes=4, max_batch=2
    ).encoder_config.encoder_stack_config
    model = (
        _config(input_dim=8, output_dim=8, block_config=block, noise_scale=0.0)
        .build()
        .eval()
    )
    x = torch.randn(1, 3, 8)
    pad = torch.tensor([[False, False, True]])
    state = model(GuidedParticlesLayerState(x, key_padding_mask=pad))
    trimmed = model(GuidedParticlesLayerState(x[:, :2]))
    torch.testing.assert_close(state.hidden[:, :2], trimmed.hidden)
    torch.testing.assert_close(
        state.decision.guide_logits, trimmed.decision.guide_logits
    )
    assert state.hidden[:, 2].count_nonzero() == 0 and state.key_padding_mask is pad
    empty = model(GuidedParticlesLayerState(x, key_padding_mask=torch.ones_like(pad)))
    assert (
        not empty.hidden.count_nonzero()
        and not empty.decision.guide_logits.count_nonzero()
    )


def test_training_causal_and_mutable_proposals_fail_without_side_effects():
    from emperor.attention import AttentionLayerState

    x = torch.zeros(2, 2, 1)
    model = _config().build()
    with pytest.raises(ValueError, match="eval"):
        model(LayerState(x))
    model.eval()
    causal = AttentionLayerState(
        x, attention_mask=torch.ones(2, 2, dtype=torch.bool).triu(1)
    )
    with pytest.raises(ValueError, match="causal"):
        model(causal)
    failing = (
        _config(
            block_config=FailingStochasticStateBlockConfig(fail_on_transition_step=1),
            max_steps=3,
        )
        .build()
        .eval()
    )
    original = torch.get_rng_state()
    state = GuidedParticlesLayerState(x)
    with pytest.raises(RuntimeError, match="target transition failed"):
        failing(state)
    assert failing.block_model.transition_step.item() == 0
    assert failing.recurrent_iteration_schedule.active_iterations == 2
    assert state.hidden is x and state.population is None and state.decision is None
    assert torch.equal(torch.get_rng_state(), original)
    failing.block_model.cfg.fail_on_transition_step = None
    with pytest.raises(ValueError, match="repeatable"):
        failing(state)
    assert torch.equal(torch.get_rng_state(), original)


@pytest.mark.parametrize(
    "settings, message",
    [
        ({"particle_count": 0}, "particle_count"),
        ({"latent_updates_per_answer": True}, "latent_updates_per_answer"),
        ({"guide_strength": -0.1}, "guide_strength"),
        ({"noise_scale": float("inf")}, "noise_scale"),
        ({"resampling_threshold": 1.1}, "resampling_threshold"),
        ({"terminal_only_flag": 1}, "terminal_only_flag"),
        ({"max_proposal_calls": 7}, "max_proposal_calls"),
        (
            {
                "residual_config": AttentionResidualConfig(
                    block_size=1, rms_norm_epsilon=1e-6
                )
            },
            "history",
        ),
        (
            {"smooth_iteration_growth_flag": True, "no_gradient_transition_count": 0},
            "smooth",
        ),
    ],
)
def test_invalid_configuration_precedes_parameter_and_noise_initialization(
    settings, message
):
    initial = torch.get_rng_state()
    with pytest.raises((ValueError, TypeError), match=message):
        _config(**settings).build()
    assert torch.equal(torch.get_rng_state(), initial)


def test_bounded_population_precedes_proposals():
    model = _identity(max_particle_elements=8)
    with pytest.raises(ValueError, match="max_particle_elements"):
        model(GuidedParticlesLayerState(torch.zeros(3, 3, 1, dtype=torch.double)))
    assert not model.block_model.calls


def test_only_selected_rows_reset_weights_and_unselected_mass_survives(monkeypatch):
    model = _identity()
    with torch.no_grad():
        model.block_model.scale.zero_()
    strong = math.log(3)
    weak = math.log(1.5)
    pending = _fixed_noise(
        monkeypatch,
        [
            [0, 0],
            [strong, weak],
            [0, 0],
            [-strong, -weak],
            [0, 0],
            [0, 0],
            [0, 0],
            [0, 0],
        ],
    )
    history = []
    with model.step.register_forward_hook(lambda m, i, out: history.append(out)):
        out = model(GuidedParticlesLayerState(torch.zeros(2, 1, dtype=torch.double)))
    assert not pending
    assert history[0].decision.resampled.tolist() == [True, False]
    expected = out.hidden.new_tensor([[0.5, 0.5], [0.6, 0.4]])
    torch.testing.assert_close(history[0].population.log_weights.exp(), expected)
    torch.testing.assert_close(out.decision.weights, expected)


def test_offset_grid_and_normalization_are_example_local(monkeypatch):
    model = _identity()
    with torch.no_grad():
        model.block_model.scale.zero_()
    q = math.log(3)
    pending = _fixed_noise(
        monkeypatch,
        [
            [0, 0],
            [q, q],
            [0, 0],
            [-q, -q],
            [0, 0],
            [0, 0],
            [0, 0],
            [0, 0],
        ],
    )
    offsets = torch.tensor([[0.2], [0.9]], dtype=torch.double)
    monkeypatch.setattr(torch, "rand", lambda shape, **kwargs: offsets)
    history = []
    with model.step.register_forward_hook(lambda m, i, out: history.append(out)):
        model(GuidedParticlesLayerState(torch.zeros(2, 1, dtype=torch.double)))
    assert not pending
    assert history[0].decision.ancestors.tolist() == [[0, 0], [0, 1]]
    torch.testing.assert_close(
        history[0].population.answers[1, :, 0], offsets.new_tensor([q, -q])
    )


def test_separate_problems_and_guide_are_stable_with_low_precision_and_zero_strength():
    model = (
        _config(guide_strength=0.0, resampling_threshold=1.0).build().bfloat16().eval()
    )
    x = torch.zeros(2, 3, 1, dtype=torch.bfloat16)
    out = model(GuidedParticlesLayerState(x))
    assert out.hidden.dtype == torch.bfloat16
    assert out.decision.weights.dtype == torch.float32
    assert out.decision.winner.tolist() == [0, 0]
    torch.testing.assert_close(out.decision.weights, torch.full((2, 2), 0.5))
    torch.testing.assert_close(out.hidden, out.population.answers[:, 0])


def test_uniform_round_cannot_resample_at_a_strict_threshold_of_one():
    model = (
        _config(
            particle_count=7,
            guide_strength=0.0,
            resampling_threshold=1.0,
        )
        .build()
        .eval()
    )
    decisions = []
    with model.step.register_forward_hook(
        lambda m, i, out: decisions.append(out.decision)
    ):
        model(GuidedParticlesLayerState(torch.zeros(2, 1)))
    assert not decisions[0].resampled.any()
    assert decisions[0].relative_ess.tolist() == [1, 1]


def test_nonfinite_perturbations_fail_even_with_a_zero_strength_guide():
    model = _config(noise_scale=1e100, guide_strength=0.0).build().eval()
    with pytest.raises(FloatingPointError, match="proposal"):
        model(GuidedParticlesLayerState(torch.zeros(2, 1)))


def test_selective_resampling_does_not_change_next_problem_noise():
    model = _identity(guide_strength=20.0)
    outcomes = []
    histories = []
    for first in (-20.0, 20.0):
        history = []
        torch.manual_seed(33)
        problem = torch.tensor([[first], [200.0]], dtype=torch.double)
        with model.step.register_forward_hook(
            lambda m, i, out, h=history: h.append(out)
        ):
            outcomes.append(model(GuidedParticlesLayerState(problem)))
        histories.append(history)
    assert histories[0][0].decision.resampled.tolist() == [True, False]
    assert histories[1][0].decision.resampled.tolist() == [False, False]
    torch.testing.assert_close(outcomes[0].hidden[1], outcomes[1].hidden[1])
    for key in ("answers", "latents", "log_weights"):
        torch.testing.assert_close(
            getattr(outcomes[0].population, key)[1],
            getattr(outcomes[1].population, key)[1],
        )


@pytest.mark.parametrize(
    "setting",
    [
        {"guide_strength": 0.0, "particle_count": 7, "resampling_threshold": 1.0},
        {"resampling_threshold": 0.0},
        {"particle_count": 1},
        {"noise_scale": 0.0},
        {"terminal_only_flag": True},
    ],
)
def test_disabled_resampling_consumes_no_uniform_draw(monkeypatch, setting):
    model = _identity(**setting)
    monkeypatch.setattr(torch, "rand", lambda *a, **k: pytest.fail("unused offset"))
    model(GuidedParticlesLayerState(torch.zeros(2, 1, dtype=torch.double)))


def test_zero_offset_cannot_select_a_parent_with_zero_mass(monkeypatch):
    model = _identity()
    pending = _fixed_noise(monkeypatch, [0, -2000, 0, 5, 0, 0, 0, 0])
    monkeypatch.setattr(torch, "rand", lambda shape, **kw: torch.zeros(shape, **kw))
    decisions = []
    with model.step.register_forward_hook(
        lambda m, i, out: decisions.append(out.decision)
    ):
        model(GuidedParticlesLayerState(torch.zeros(1, 1, dtype=torch.double)))
    assert not pending
    assert decisions[0].weights.tolist() == [[0, 1]]
    assert decisions[0].ancestors.tolist() == [[1, 1]]
