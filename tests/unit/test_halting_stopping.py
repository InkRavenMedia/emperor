import pytest
import torch

from emperor.layers import LayerState
from unit.test_recurrent_composition_tiny_recursive_model import _config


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
