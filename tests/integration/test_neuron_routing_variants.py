from copy import deepcopy

import pytest
import torch

from emperor.linears import LinearLayerConfig
from emperor.neuron import (
    FixedRoundsExitConfig,
    IndependentFeedbackConfig,
    LocalLearningBatch,
    NeuronClusterConfig,
    NeuronFeedbackConfig,
    NeuronFeedbackOptions,
    NeuronUpdateOptions,
    PreviousVisitSumConfig,
)
from emperor.sampler import (
    DecayBalanceConfig,
    ExactBalanceConfig,
    GatedBalanceConfig,
    HistogramBalanceConfig,
    IntegralBalanceConfig,
    SignBalanceConfig,
)
from emperor.transformer import TransformerEncoderLayerState
from unit.test_neuron import NeuronTestCase
from unit.test_neuron_local_routing import _local_cluster, _Scale

BALANCERS = (
    SignBalanceConfig(),
    IntegralBalanceConfig(),
    GatedBalanceConfig(),
    DecayBalanceConfig(),
    HistogramBalanceConfig(bins=8),
    ExactBalanceConfig(),
)


def set_terminal(neuron, *destinations):
    terminal = neuron.terminal
    router = terminal.sampler.router.model.layers[0].model
    choices = terminal.neuron_connections.tolist()
    slots = [choices.index([x, 1, 1]) for x in destinations]
    with torch.no_grad():
        router.weight_params.zero_()
        router.bias_params.fill_(-4)
        for rank, slot in enumerate(slots):
            router.bias_params[slot] = 2 - rank
    return router, slots


@pytest.mark.parametrize(
    ("balance", "expected"),
    [
        (BALANCERS[0], -0.001),
        (BALANCERS[1], -0.008),
        (BALANCERS[2], -0.048),
        (BALANCERS[3], -0.001 * 32 / 9),
        (BALANCERS[4], -11 / 12),
        (BALANCERS[5], -6 + 15 / 27),
    ],
)
def test_repeated_tensor_departures_share_one_window(balance, expected):
    neuron = NeuronTestCase().neuron_config()
    sampler = neuron.terminal_config.sampler_config
    sampler.top_k = 3
    sampler.normalize_probabilities_flag = isinstance(
        balance, (GatedBalanceConfig, HistogramBalanceConfig)
    )
    sampler.balancing_config = balance
    cfg = NeuronClusterConfig(
        x_axis_total_neurons=2,
        y_axis_total_neurons=1,
        z_axis_total_neurons=1,
        max_steps=2,
        neuron_config=neuron,
        entry_sampler_config=NeuronTestCase().sampler_config(num_experts=2, top_k=1),
    )
    model = cfg.build().train()
    entry = model.entry_sampler.router.model.layers[0].model
    with torch.no_grad():
        entry.weight_params.zero_()
        entry.bias_params.copy_(torch.tensor([2.0, -2.0]))
    sender, receiver = model.cluster.values()
    router, slots = set_terminal(sender, 1, 2, 0)
    inputs = torch.ones(2, 4, requires_grad=True)
    output, loss, trace = model(inputs, return_trace=True)
    assert loss.item() == 0
    assert len(trace.steps) == 2
    for step in trace.steps:
        assert step.selected_coordinates[:, :, 0].tolist() == [[1, 2, 0]] * 2
        assert step.valid_mask.tolist() == [[True, True, False]] * 2
        assert step.escape_mask.tolist() == [[False, False, True]] * 2
    # Four departures choose three slots of 27, including a real escape.
    # R05 bins are 0, 1, 2 and 24 copies of 4. R06 margins are -6, -5, -4 and 0.
    state = sender.terminal.sampler.sampler_model.balance
    assert state.bias[slots[0]].item() == pytest.approx(expected, abs=1e-6)
    assert not receiver.terminal.sampler.sampler_model.balance.bias.any()
    output.sum().backward()
    assert router.bias_params.grad.abs().sum() > 0
    assert inputs.grad.abs().sum() > 0
    saved = deepcopy(model.state_dict())
    restored = cfg.build()
    restored.load_state_dict(saved, strict=True)
    torch.testing.assert_close(restored.eval()(inputs), model.eval()(inputs))
    torch.testing.assert_close(restored.state_dict(), saved)
    torch.testing.assert_close(restored.train()(inputs), model.train()(inputs))
    torch.testing.assert_close(restored.state_dict(), model.state_dict())


@pytest.mark.training
@pytest.mark.parametrize("balance", BALANCERS)
@pytest.mark.parametrize("policy", list(NeuronUpdateOptions))
def test_packed_memory_revisit_credits_only_the_eligible_sender(balance, policy):
    torch.manual_seed(173)
    feedback = NeuronFeedbackConfig(
        feedback_option=NeuronFeedbackOptions.MEMORY,
        projections=IndependentFeedbackConfig(memory=LinearLayerConfig(bias_flag=True)),
        memory=PreviousVisitSumConfig(),
    )
    cfg = _local_cluster(
        FixedRoundsExitConfig(rounds=2),
        count=5,
        feedback=feedback,
        update_option=policy,
    ).cfg
    cfg.entry_sampler_config = NeuronTestCase().sampler_config(num_experts=5, top_k=2)
    sampler = cfg.neuron_config.terminal_config.sampler_config
    sampler.top_k = 1
    sampler.balancing_config = balance
    model = cfg.build().train().double()
    assert model.entry_sampler.sampler_model.balance is None
    entry = model.entry_sampler.router.model.layers[0].model
    with torch.no_grad():
        entry.weight_params.zero_()
        entry.bias_params.zero_()
        entry.weight_params[0, :2] = torch.tensor([2.0, 1.0])
        entry.weight_params[2, 2:4] = torch.tensor([2.0, 1.0])
    for neuron in model.cluster.values():
        neuron.nucleus.model = _Scale(1.0)
    first, receiver, second, _, idle = model.cluster.values()
    left, first_slots = set_terminal(first, 2)
    right, second_slots = set_terminal(second, 2)
    assert first_slots != second_slots
    hidden = torch.eye(4, dtype=torch.double)[[0, 2], None].expand(-1, 4, -1)
    padding = torch.tensor([[False, True, False, False], [True, False, True, False]])
    inputs = TransformerEncoderLayerState(hidden, key_padding_mask=padding)
    with LocalLearningBatch.capture() as recording:
        result, trace = model(inputs, return_trace=True)
        local = recording.loss()
    assert trace.entry_selected_coordinates[:, :, 0].tolist() == [[1, 2], [3, 4]]
    assert trace.exit_coordinates[:, 0].tolist() == [2, 2]
    assert receiver.batch_counter == 2
    assert idle.batch_counter == 0
    assert not result.hidden[padding].any()
    assert recording.metrics["memory_elements"] == 3 * hidden.size(-1)
    (result.hidden.sum() + local).backward()
    assert left.bias_params.grad.abs().sum() > 0
    assert right.bias_params.grad is None
    for sender, slot in ((first, first_slots[0]), (second, second_slots[0])):
        bias = sender.terminal.sampler.sampler_model.balance.bias
        assert bias[slot] < 0
        assert (bias < 0).sum() == 1
    assert not receiver.terminal.sampler.sampler_model.balance.bias.any()
    if policy is NeuronUpdateOptions.PER_VISIT:
        assert recording.metrics["memory_matches"] == 1
        assert recording.metrics["local_steps"] == 1
        assert recording.supervise() == 1


def test_escape_becomes_a_real_receiver_then_prunes_without_reassigning_slots():
    torch.manual_seed(733)
    neuron = NeuronTestCase().neuron_config()
    sampler = neuron.terminal_config.sampler_config
    sampler.top_k = 1
    sampler.balancing_config = GatedBalanceConfig()
    cfg = NeuronClusterConfig(
        x_axis_total_neurons=2,
        initial_x_axis_total_neurons=1,
        y_axis_total_neurons=1,
        z_axis_total_neurons=1,
        max_steps=1,
        neuron_config=neuron,
        growth_threshold=1,
        pruning_threshold=1,
        mitosis_initialization_flag=True,
    )
    model = cfg.build().train()
    assert model.entry_sampler.sampler_model.balance is None
    parent = model.cluster["neuron_1_1_1"]
    _, (slot,) = set_terminal(parent, 2)
    controller = parent.terminal.sampler.sampler_model.balance
    inputs = torch.ones(3, 4)
    _, _, escaped = model(inputs, return_trace=True)
    assert escaped.steps[0].escape_mask.all()
    assert controller.previous_error[slot] == -26
    child = model.cluster["neuron_2_1_1"]
    fresh = child.terminal.sampler.sampler_model.balance
    assert not fresh.bias.any()
    assert not fresh.previous_error.any()
    restored = cfg.build().train()
    restored.load_state_dict(deepcopy(model.state_dict()), strict=True)
    _, _, live = restored(inputs, return_trace=True)
    assert live.steps[0].valid_mask.all()
    assert live.steps[0].selected_coordinates.tolist() == [[[2, 1, 1]]] * 3
    parent = restored.cluster["neuron_1_1_1"]
    controller = parent.terminal.sampler.sampler_model.balance
    assert controller.bias[slot].item() == pytest.approx(-2 * 26 * 0.006)
    set_terminal(parent, 1)
    restored(inputs)
    assert "neuron_2_1_1" not in restored.cluster
    assert parent.terminal.neuron_connections[slot].tolist() == [2, 1, 1]
    assert controller.previous_error[slot] == 1
    assert not any("neuron_2_1_1" in name for name in restored.state_dict())
