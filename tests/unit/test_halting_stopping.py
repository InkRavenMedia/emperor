import pytest
import torch

from emperor.halting import AccelerationConfig
from emperor.layers import LayerState
from unit.test_recurrent_composition_tiny_recursive_model import _config


def test_constant_drift_and_streak_reset():
    policy = AccelerationConfig(0.01)
    x = torch.zeros(2, 2, 1)
    valid = torch.tensor([[True, False], [True, True]])
    state = None
    for i, second in enumerate([1.0, 2.0, 4.0, 6.0, 8.0], 1):
        next_x = torch.tensor([[[float(i)], [float("nan")]], [[second], [second]]])
        state = policy.advance(state, x, next_x, valid)
        assert state.halt_mask.tolist() == [i >= 3, i >= 5]
        assert not state.velocity.requires_grad
        x = next_x


def test_acceleration_only_compares_eligible_trm_answers():
    cfg = _config(answer_update_count=6, no_gradient_transition_count=0)
    cfg.stopping_config = AccelerationConfig(1e8)
    model = cfg.build().eval()
    with torch.no_grad():
        result = model(LayerState(torch.ones(2, 1)))
    assert len(model.block_model.inputs) == 9
    assert result.hidden.isfinite().all()


def act(min_steps=1, threshold=0.99):
    from emperor.halting import (
        AdaptiveComputationTimeConfig,
        HaltingHiddenStateModeOptions,
    )
    from models._cluster_config import _projection

    return AdaptiveComputationTimeConfig(
        input_dim=1,
        halting_gate_config=_projection(1, 1),
        ponder_cost_weight=0.0,
        min_steps=min_steps,
        threshold=threshold,
        hidden_state_mode=HaltingHiddenStateModeOptions.RAW,
    ).build()


def test_additive_act_forced_remainder_gradients():
    policy = act()
    bias = policy.halting_gate_model.layers[0].model.bias_params
    weight = policy.halting_gate_model.layers[0].model.weight_params
    with torch.no_grad():
        weight.fill_(torch.log(torch.tensor(3.0)) / 3)
        bias.copy_(-4 * weight.flatten())
    state = None
    for value in (1.0, 4.0, 9.0):
        state, _ = policy.update_halting_state(
            state, torch.tensor([[value]]), final_step=value == 9
        )
    result, loss = policy.finalize_weighted_accumulation(state, state.output_hidden)
    assert result.item() == pytest.approx(4.5)
    assert loss.item() == 0 and not loss.requires_grad
    result.backward()
    assert bias.grad.item() == pytest.approx(-2.75)
    assert weight.grad.item() == pytest.approx(-6.5)


def test_act_eligible_answers_and_cap():
    policy = act(2, 0.5)
    with torch.no_grad():
        for param in policy.parameters():
            param.zero_()
    first, _ = policy.update_halting_state(None, torch.ones(1, 1))
    assert first.accumulated_halt_probabilities.item() == 0
    second, _ = policy.update_halting_state(first, torch.full((1, 1), 2.0))
    assert second.halt_mask.item()
    assert second.accumulated_halt_probabilities.item() == 1.0
    third, _ = policy.update_halting_state(second, torch.ones(1, 1))
    assert third.accumulated_hidden.item() == 2.0


@pytest.mark.parametrize("depth", [1, 2])
def test_act_real_trm_gradient(depth):
    cfg = _config(answer_update_count=depth, no_gradient_transition_count=0)
    cfg.halting_config = act().cfg
    model = cfg.build()
    gate = model.pipeline.halting.model.halting_gate_model
    with torch.no_grad():
        for parameter in gate.parameters():
            parameter.zero_()
    result = model(LayerState(torch.ones(2, 1)))
    result.hidden.sum().backward()
    gradients = [param.grad for param in gate.parameters()]
    assert any(g is not None and g.abs().sum() > 0 for g in gradients) == (depth > 1)


def test_act_adaptive_projection():
    from models._projection_model import default_adaptive_projection

    cfg = act().cfg
    cfg.halting_gate_config.layer_config.layer_model_config = (
        default_adaptive_projection(hidden_dim=3, num_layers=2, bias_flag=True)
    )
    policy = cfg.build()
    state, _ = policy.update_halting_state(None, torch.tensor([[1.0], [2.0]]))
    assert state.accumulated_hidden.isfinite().all()


def test_pixel_categorical_entropy_excludes_invalid_positions():
    from emperor.halting import PixelEntropyConfig

    pixels = torch.tensor(
        [[[0.99, 0.01], [1.0, 0.0]], [[0.99, 0.01], [1.0, 0.0]]]
    ).log()
    policy = PixelEntropyConfig()
    valid = torch.tensor([[True, True], [True, False]])
    assert policy.ready(pixels, valid).tolist() == [True, False]
    assert not policy.ready(pixels, torch.zeros_like(valid)).any()
    with pytest.raises(ValueError):
        policy.ready(pixels[:, 0], valid)


def test_raven_uses_uniform_start_then_previous_to_current():
    from emperor.halting import RavenConfig

    assert RavenConfig().start().observe(torch.zeros(1, 3)).item()
    run = RavenConfig(kl_threshold=0.5).start()
    assert not run.observe(torch.tensor([[0.99, 0.01]]).log()).item()
    assert run.observe(torch.tensor([[0.7, 0.3]]).log()).item()


def test_per_token_first_stable_answer_keeps_context():
    from emperor.halting import TokenConvergenceConfig

    policy = TokenConvergenceConfig(0.01)
    valid = torch.tensor([[True, True, False]])
    state = None
    for step, probs in enumerate([[0.5, 0.5], [0.5, 0.9], [0.9, 0.88]], 1):
        p = torch.tensor([probs + [0.0]])
        logits = torch.stack((p, 1 - p), -1).log()
        hidden = torch.full((1, 3, 1), float(step))
        state = policy.advance(state, hidden, logits, valid)
    assert state.depths.tolist() == [[2, 3, 0]]
    assert state.output_hidden[0, :2, 0].tolist() == [2, 3]
    assert state.halt_mask.all()


def test_cate_threshold_and_reset():
    from emperor.halting import CATEConfig

    run = CATEConfig(
        initial_threshold=0.9, agreement_steps=3, discount=0.8, smoothing=0.5
    ).start()
    for i, p in enumerate([0.6, 0.6, 0.35, 0.35]):
        assert run.observe(torch.tensor([[p, 1 - p]]).log()).item() == (i == 3)
    assert run.streak.item() == 2
    assert run.threshold.item() == pytest.approx(0.65625)


def test_dynamic_confidence_strict_and_scaled():
    from emperor.halting import DynamicConfidenceConfig

    x = torch.tensor([[9.0, 1.0]]).log()
    assert DynamicConfidenceConfig(scale=1.0, threshold=0.8).start().observe(x).item()
    assert (
        not DynamicConfidenceConfig(scale=2.0, threshold=0.8).start().observe(x).item()
    )
    assert (
        not DynamicConfidenceConfig(scale=1.0, threshold=0.5)
        .start()
        .observe(torch.zeros(1, 2))
        .item()
    )
    for bad in (0, -1, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            DynamicConfidenceConfig(scale=bad, threshold=0.9)


def test_full_answer_window_includes_confidence_spike():
    from emperor.halting import AnswerConvergenceConfig

    run = AnswerConvergenceConfig().start()
    outputs = [
        run.observe(torch.tensor([[p, 1 - p]]).log()).item()
        for p in [0.001, 0.999, 0.999, 0.999]
    ]
    assert outputs == [False, False, False, True]
    run = AnswerConvergenceConfig().start()
    assert [run.observe(torch.tensor([[100.0, 0.0]])).item() for i in range(3)] == [
        False,
        False,
        True,
    ]


def test_continuous_stability_means_valid_components():
    from emperor.halting import ContinuousStabilityConfig

    run = ContinuousStabilityConfig(distance_threshold=0.6).start()
    valid = torch.tensor([[True, False], [True, True]])
    positions = torch.tensor([[0, 1], [0, 1]])
    x = torch.zeros(2, 2, 2)
    assert not run.observe(x, valid, positions).any()
    x[:, 0, 0] = 1.0
    x[:, 1] = 100.0
    assert run.observe(x, valid, positions).tolist() == [True, False]
    with pytest.raises(ValueError):
        run.observe(x, valid, positions.flip(1))


def test_js_identical_at_zero_threshold():
    from emperor.halting import AnswerConvergenceConfig

    x = torch.randn(128, 5, dtype=torch.float64)
    run = AnswerConvergenceConfig(
        js_threshold=0.0, confidence_threshold=0.0, window=2
    ).start()
    run.observe(x)
    assert run.observe(x).all()


def test_neighborhood_commits_simultaneously_and_retains_context():
    from emperor.halting import JustOnTimeConfig

    rule = JustOnTimeConfig(radius=1, maximum=9.0)
    tokens = torch.tensor([[6, 7, 7, 7, 0]])
    valid = torch.tensor([[True, True, True, True, False]])
    resolved = torch.tensor([[True, False, False, False, False]])
    candidates = valid & ~resolved
    logits = torch.tensor([[[7.0, 1.0]]]).log().expand(1, 5, 2)
    result = rule.commit(tokens, logits, valid, resolved, candidates)
    assert result.tokens.tolist() == [[6, 0, 7, 7, 0]]
    assert result.resolved.tolist() == [[True, True, False, False, False]]
    assert not result.done.item()
    ties = rule.commit(tokens, torch.zeros_like(logits), valid, resolved, candidates)
    assert torch.equal(ties.tokens, tokens)
    forced = rule.commit(
        tokens, logits, valid, resolved, candidates, scheduled=candidates
    )
    assert forced.done.item()


def test_full_context_preserves_ratio_floor_for_large_maximum():
    from emperor.halting import JustOnTimeConfig

    resolved = torch.tensor([[True, False, True]])
    result = JustOnTimeConfig(radius=1, maximum=1e20).commit(
        torch.tensor([[1, 7, 1]]),
        torch.zeros(1, 3, 2),
        torch.ones_like(resolved),
        resolved,
        ~resolved,
    )
    assert result.tokens.tolist() == [[1, 7, 1]]


def test_token_cap_rejects_changed_padding():
    from emperor.halting import TokenConvergenceConfig
    from emperor.transformer import TransformerDecoderLayerState

    policy = TokenConvergenceConfig(0.1)
    hidden = torch.zeros(1, 2, 3)
    valid = torch.tensor([[True, False]])
    state = policy.advance(None, hidden, torch.zeros(1, 2, 2), valid)
    output = TransformerDecoderLayerState(hidden=hidden, target_key_padding_mask=valid)
    with pytest.raises(ValueError, match="fixed positions"):
        policy.check_answer(state, hidden, output, True)


def test_act_existing_monitor_observes_masked_survival_and_releases_graph():
    from emperor.halting import HaltingUsageTrackerManager

    policy = act()
    manager = HaltingUsageTrackerManager()
    initial_keys = tuple(policy.state_dict())
    tracker = manager.attach(policy)
    with torch.no_grad():
        for parameter in policy.parameters():
            parameter.zero_()
    valid = torch.tensor([True, True, False])
    inputs = torch.tensor([[1.0], [3.0], [5.0]], requires_grad=True)
    state, _ = policy.update_halting_state(None, inputs, valid=valid)
    state, _ = policy.update_halting_state(
        state, inputs * 2, valid=valid, final_step=True
    )
    output, loss = policy.finalize_weighted_accumulation(state, state.output_hidden)
    output[valid].sum().backward()
    assert tracker.last_survival.tolist() == [1, 0]
    assert tracker.last_step_count.item() == 2
    assert tracker.last_halted_fraction.item() == 1
    assert tracker.last_ponder_loss.item() == loss.item() == 0
    assert all(t.grad_fn is None for t in tracker.buffers())
    manager.detach(policy)
    assert tuple(policy.state_dict()) == initial_keys


@pytest.mark.parametrize("invalid", [float("inf"), float("nan"), -0.1, True])
def test_invalid_tolerances_are_rejected(invalid):
    from emperor.halting import (
        ConfidenceStabilityConfig,
        DynamicConfidenceConfig,
        JustOnTimeConfig,
        TokenConvergenceConfig,
    )

    for policy in (
        ConfidenceStabilityConfig,
        TokenConvergenceConfig,
        AccelerationConfig,
    ):
        with pytest.raises(ValueError):
            policy(invalid)
    with pytest.raises(ValueError):
        DynamicConfidenceConfig(invalid, 0.5)
    with pytest.raises(ValueError):
        JustOnTimeConfig(decay=invalid)


def test_masked_classes_cannot_contribute_mass_or_hide_nonfinite_values():
    from emperor.halting import ConfidenceStabilityConfig

    run = ConfidenceStabilityConfig(0.01, 0.01).start()
    prior = torch.tensor(
        [[2.0, -torch.inf, -1e30], [0.0, 0.0, -torch.inf]], requires_grad=True
    )
    assert not run.observe(prior).any()
    assert run.observe(prior).tolist() == [True, False]
    assert run.previous.grad_fn is None
    for invalid in [torch.nan, torch.inf, -torch.inf]:
        with pytest.raises(ValueError):
            run.observe(torch.full_like(prior, invalid))
    assert run.step == 2


def test_act_checks_only_eligible_logits_and_rejects_without_advancing_state():
    original = act(min_steps=2)

    class RejectingValidator(original.VALIDATOR):
        @staticmethod
        def validate_finite_logits(logits):
            raise RuntimeError("rejected eligible logits")

    class RejectingACT(type(original)):
        VALIDATOR = RejectingValidator

    policy = RejectingACT(original.cfg)
    hidden = torch.tensor([[2.0], [float("nan")]])
    valid = torch.tensor([True, False])
    previous, _ = policy.update_halting_state(None, hidden, valid=valid)
    before = previous.step_count.clone()
    with pytest.raises(RuntimeError, match="rejected eligible logits"):
        policy.update_halting_state(previous, hidden, valid=valid)
    torch.testing.assert_close(previous.step_count, before)
    assert previous.accumulated_halt_probabilities.tolist() == [0, 0]
    final, _ = policy.update_halting_state(
        previous, hidden, final_step=True, valid=valid
    )
    assert final.accumulated_halt_probabilities.tolist() == [1, 0]
    with pytest.raises(ValueError, match="Nonfinite active ACT state"):
        policy.update_halting_state(None, hidden, valid=torch.ones_like(valid))


def test_prediction_history_substitution_rejects_before_any_state_change():
    from emperor.halting import ConfidenceStabilityConfig

    history = ConfidenceStabilityConfig().start()

    class RejectingValidator(history.VALIDATOR):
        @staticmethod
        def validate_prediction_history(previous, current):
            if previous is not None:
                raise RuntimeError("unchanged history")

    class RejectingHistory(type(history)):
        VALIDATOR = RejectingValidator

    history = RejectingHistory(ConfidenceStabilityConfig())
    logits = torch.tensor([[2.0, -torch.inf]])
    history.observe(logits)
    previous = history.previous
    halted = history.halted
    with pytest.raises(RuntimeError, match="unchanged history"):
        history.observe(logits)
    assert history.step == 1
    assert history.previous is previous
    assert history.halted is halted


def test_acceleration_rejection_keeps_the_previous_velocity_and_validity():
    policy = AccelerationConfig(0.1)
    hidden = torch.tensor([[1.0], [2.0]])
    old = policy.advance(None, hidden, hidden)
    velocity = old.velocity.clone()
    valid = old.valid.clone()
    assert policy.VALIDATOR.validate_aligned_states(hidden, hidden) is None
    with pytest.raises(ValueError, match="fixed positions and masks"):
        policy.advance(old, hidden, hidden, ~valid)
    torch.testing.assert_close(old.velocity, velocity)
    torch.testing.assert_close(old.valid, valid)
