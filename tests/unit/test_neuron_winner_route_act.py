"""Image-aligned route ACT with separate predictors at occupied Neurons."""

from dataclasses import replace
from unittest.mock import patch

import pytest
import torch
from torch import nn

from emperor.halting import AdaptiveComputationTimeConfig, HaltingHiddenStateModeOptions
from emperor.layers import AttentionResidualConfig
from emperor.linears import LinearLayerConfig
from emperor.neuron import (
    NeuronClusterConfig,
    NeuronHaltingOwnerOptions,
    NeuronSequenceRoutingOptions,
)
from emperor.transformer import TransformerEncoderLayerState
from unit.test_neuron import NeuronTestCase, ScriptedSampler
from unit.test_neuron_routing_integrity import _ExpandingProcessor
from unit.test_transformer import encoder_stack


class _Shift(nn.Module):
    def __init__(self, shift):
        super().__init__()
        self.shift = nn.Parameter(torch.tensor(shift))
        self.batch_sizes = []

    def forward(self, state):
        self.batch_sizes.append(state.hidden.size(0))
        return replace(state, hidden=state.hidden + self.shift)


def _cluster(*, hops=3, winner=True, minimum=2, history=False, balance=None):
    fixture = NeuronTestCase()
    neuron = fixture.full_sampler_neuron_config(
        model_config=encoder_stack(embedding_dim=4, num_layers=1)
    )
    neuron.terminal_config.sampler_config = fixture.sampler_config(top_k=2)
    if history:
        neuron.sequence_residual_config = AttentionResidualConfig(
            residual_dim=4,
            block_size=1,
            rms_norm_epsilon=1e-6,
            model_config=LinearLayerConfig(bias_flag=False),
        )
    options = (
        {"halting_owner": NeuronHaltingOwnerOptions.WINNING_NEURON} if winner else {}
    )
    cluster = NeuronClusterConfig(
        x_axis_total_neurons=2,
        y_axis_total_neurons=1,
        z_axis_total_neurons=1,
        max_steps=hops,
        sequence_routing_mode=NeuronSequenceRoutingOptions.LEARNED,
        sequence_preserve_positions=True,
        routing_balance_loss_weight=balance,
        neuron_config=neuron,
        halting_config=AdaptiveComputationTimeConfig(
            threshold=0.999,
            min_steps=minimum,
            ponder_cost_weight=0.0,
            hidden_state_mode=HaltingHiddenStateModeOptions.RAW,
            halting_gate_config=fixture.router_config(4, 1).model_config,
        ),
        **options,
    ).build()
    cluster.entry_sampler = ScriptedSampler([0, 1], [0.75, 0.25])
    for site, shift in zip(cluster.cluster.values(), (1.0, 5.0), strict=True):
        site.nucleus.model = _Shift(shift)
    return cluster.double().eval()


class _Departures(nn.Module):
    """Script the outgoing top-two pairs, with zero denoting a missing cell."""

    def __init__(self, neuron, *rounds):
        super().__init__()
        self.inputs = []
        self.rounds = iter(rounds)
        coordinates = neuron.terminal.neuron_connections.tolist()
        self.indices = {
            1: coordinates.index([1, 1, 1]),
            2: coordinates.index([2, 1, 1]),
        }
        self.indices[0] = next(i for i, (_, y, _) in enumerate(coordinates) if y != 1)
        neuron.terminal.sampler = self

    def sample_probabilities_and_indices(self, hidden):
        self.inputs.append(hidden)
        pairs = next(self.rounds)
        assert len(pairs) == hidden.size(0)
        return (
            hidden.new_tensor([[weight, 1 - weight] for _, _, weight in pairs]),
            hidden.new_tensor(
                [[self.indices[i], self.indices[j]] for i, j, _ in pairs],
                dtype=torch.long,
            ),
            None,
            hidden.new_zeros(()),
        )


class _Scores:
    def __init__(self, monkeypatch, neuron, *probabilities):
        self.inputs = []
        self.logits = [
            torch.tensor(group, dtype=torch.float64).logit().requires_grad_()
            for group in probabilities
        ]
        monkeypatch.setattr(
            neuron.route_halting_model.halting_gate_model, "forward_hidden", self
        )

    def __call__(self, hidden):
        logits = self.logits[len(self.inputs)]
        assert logits.numel() == len(hidden)
        self.inputs.append(hidden)
        return logits[:, None]


def test_changed_winners_share_mass_not_gates_and_only_survivors_depart(monkeypatch):
    cluster = _cluster()
    first, second = cluster.cluster.values()
    # Round 2 includes a tie (first slot wins), and a relay to an empty runner-up.
    # In round 3 image 1 halts and image 2 escapes despite an occupied runner-up.
    first_routes = _Departures(
        first,
        [(1, 2, 0.5), (1, 2, 0.25), (1, 0, 0.75)],
        [(1, 2, 0.125), (0, 2, 0.75)],
    )
    second_routes = _Departures(second, [(1, 2, 0.75)], [(1, 2, 0.25)])
    first_scores = _Scores(monkeypatch, first, [0.4, 0.3], [0.5])
    second_scores = _Scores(monkeypatch, second, [0.6], [0.55])
    valid = torch.arange(36, dtype=torch.float64).reshape(3, 3, 4)
    padding = torch.tensor([[False, True, False], [True, False, False], [False] * 3])
    hidden = valid.masked_fill(padding[..., None], torch.inf).requires_grad_()
    result, trace = cluster(
        TransformerEncoderLayerState(hidden, key_padding_mask=padding),
        return_trace=True,
    )

    pooled = torch.stack(
        [x[~mask].mean(0) for x, mask in zip(valid, padding, strict=True)]
    )
    first_pass = pooled + 2
    second_pass = pooled + pooled.new_tensor([5, 6, 2.75])[:, None]
    third_pass = pooled + pooled.new_tensor([9.5, 8, 4])[:, None]
    torch.testing.assert_close(first_routes.inputs, [first_pass, second_pass[[0, 2]]])
    torch.testing.assert_close(
        second_routes.inputs, [second_pass[[1]], third_pass[[0]]]
    )
    torch.testing.assert_close(
        first_scores.inputs, [second_pass[[0, 2]], third_pass[[1]]]
    )
    torch.testing.assert_close(
        second_scores.inputs, [second_pass[[1]], third_pass[[0]]]
    )
    assert first.nucleus.model.batch_sizes == [3, 3, 2, 1]
    assert second.nucleus.model.batch_sizes == [3, 2, 3, 1]
    expected = (
        valid
        + valid.new_tensor([0.4 * 5 + 0.55 * 9.5 + 0.05 * 13.5, 0.6 * 6 + 0.4 * 8, 4])[
            :, None, None
        ]
    )
    torch.testing.assert_close(
        result.hidden, expected.masked_fill(padding[..., None], 0)
    )
    torch.testing.assert_close(result.key_padding_mask, padding)
    assert result.loss.item() == 0
    assert trace.entry_gate_scored_mask.tolist() == [False] * 3
    round_two, round_three, cap = trace.steps
    assert round_two.gate_scored_mask.tolist() == [True] * 3
    assert round_three.gate_scored_mask.tolist() == [True, True, False]
    assert round_three.threshold_halt_mask.tolist() == [False, True, False]
    assert round_three.active_mask.tolist() == [True, False, False]
    assert cap.gate_scored_mask.tolist() == [False] * 3
    assert cap.forced_halt_mask.tolist() == [True, False, False]
    assert cap.halt_mask.tolist() == [True, True, False]
    result.hidden[:, 1:, 0].sum().backward()
    # The crossing prediction receives no direct gradient. Escaping also discards
    # that image's previous predictions. Earlier contributors trade with the cap.
    assert first_scores.logits[0].grad.tolist() == pytest.approx([0.24 * (5 - 13.5), 0])
    assert first_scores.logits[1].grad.item() == 0
    assert second_scores.logits[0].grad.item() == pytest.approx(2 * 0.24 * (6 - 8))
    assert second_scores.logits[1].grad.item() == pytest.approx(
        0.55 * 0.45 * (9.5 - 13.5)
    )
    assert hidden.grad[padding].count_nonzero() == 0
    assert first.nucleus.model.shift.grad > 0 and second.nucleus.model.shift.grad > 0


def test_two_round_cap_skips_predictors_and_fully_padded_images(monkeypatch):
    cluster = _cluster(hops=1)
    first, second = cluster.cluster.values()
    departures = _Departures(first, [(2, 1, 0.75)])
    _Departures(second)
    _Scores(monkeypatch, first)
    _Scores(monkeypatch, second)
    hidden = torch.zeros(2, 3, 4, dtype=torch.float64, requires_grad=True)
    padding = torch.tensor([[True, True, True], [False, False, False]])
    result, trace = cluster(
        TransformerEncoderLayerState(hidden, key_padding_mask=padding),
        return_trace=True,
    )
    assert first.nucleus.model.batch_sizes == second.nucleus.model.batch_sizes == [1, 1]
    assert len(departures.inputs) == 1
    assert trace.entry_active_mask.tolist() == [False, True]
    assert trace.steps[0].halt_mask.tolist() == [False, True]
    assert trace.steps[0].forced_halt_mask.tolist() == [False, True]
    torch.testing.assert_close(result.hidden[1], torch.full_like(result.hidden[1], 6))
    assert not result.hidden[0].count_nonzero()
    result.hidden.sum().backward()
    assert not hidden.grad[0].count_nonzero()


@pytest.mark.parametrize("batch_size", [0, 2])
def test_no_active_rows_preserves_masks_and_loss_without_sampling(batch_size):
    cluster = _cluster(balance=0.01)
    cluster.entry_sampler = nn.Identity()
    state = TransformerEncoderLayerState(
        torch.ones(batch_size, 3, 4, dtype=torch.float64),
        key_padding_mask=torch.ones(batch_size, 3, dtype=torch.bool),
        loss=torch.tensor(7.0),
    )
    result, trace = cluster(state, return_trace=True)
    assert result.loss.item() == 7
    assert not result.hidden.count_nonzero()
    assert not trace.entry_active_mask.any() and not trace.steps
    assert trace.entry_probabilities.shape == (batch_size, 2)


def test_each_branch_queries_its_own_response_over_raw_masked_history(monkeypatch):
    cluster = _cluster(hops=2, history=True)
    first, second = cluster.cluster.values()
    _Departures(first, [(1, 2, 0.25)])
    _Departures(second, [(1, 2, 0.75)])
    _Scores(monkeypatch, first)
    predictor = _Scores(monkeypatch, second, [0.4])
    left = first.sequence_residual.query_model
    right = second.sequence_residual.query_model
    # Zero logits give the arithmetic mean of the unpadded historical sources.
    with torch.no_grad():
        left.weight_params.zero_()
        right.weight_params.zero_()
    hidden = torch.arange(12, dtype=torch.float64).reshape(1, 3, 4)
    padding = torch.tensor([[False, True, False]])
    state = TransformerEncoderLayerState(
        hidden.masked_fill(padding[..., None], torch.inf), key_padding_mask=padding
    )
    with (
        patch.object(left, "forward_hidden", wraps=left.forward_hidden) as left_query,
        patch.object(
            right, "forward_hidden", wraps=right.forward_hidden
        ) as right_query,
    ):
        result = cluster(state)
    # Round mixtures are x+1, x+2, and x+1.75. Even after spending 0.4,
    # both next branches receive x+2, and history retains the raw x+1 and x+2.
    for query, offsets in ((left_query, [1, 2, 3]), (right_query, [5, 6, 7])):
        observed = [call.args[0] for call in query.call_args_list]
        expected = [
            (hidden + shift).masked_fill(padding[..., None], 0) for shift in offsets
        ]
        torch.testing.assert_close(observed, expected)
    torch.testing.assert_close(predictor.inputs, [hidden[:, [0, 2]].mean(1) + 2])
    torch.testing.assert_close(
        result.hidden, (hidden + 1.85).masked_fill(padding[..., None], 0)
    )
    result.hidden.sum().backward()
    assert left.weight_params.grad.abs().sum() > 0
    assert right.weight_params.grad.abs().sum() > 0


def test_last_survivor_escapes_while_runner_up_expands_sequence(monkeypatch):
    cluster = _cluster(minimum=1)
    first, second = cluster.cluster.values()
    second.nucleus.model = _ExpandingProcessor(2).double().eval()
    vector = second.nucleus.model.expansion.new_position_vector
    with torch.no_grad():
        vector.fill_(4)
    early = _Scores(monkeypatch, first, [0.4, 0.4], [0.7, 0.3])
    _Scores(monkeypatch, second)
    _Departures(first, [(1, 2, 0.75), (1, 2, 0.75)], [(0, 2, 0.75)])
    _Departures(second)
    state = TransformerEncoderLayerState(torch.zeros(2, 3, 4, dtype=torch.float64))
    result, trace = cluster(state, return_trace=True)

    # Lengths grow 3 -> 5 -> 7 -> 9. Row 0 halts at 7 with weighted readout,
    # row 1 escapes at 9 with the raw relay plus the expanded runner-up.
    assert result.hidden.shape == (2, 9, 4)
    expected = result.hidden.new_tensor([0.4 * 0.75 + 0.6 * 1.5, 1.5])
    torch.testing.assert_close(
        result.hidden[:, :3], expected[:, None, None].expand(2, 3, 4)
    )
    assert result.key_padding_mask.tolist() == [[False] * 7 + [True] * 2, [False] * 9]
    assert not result.hidden[0, 7:].count_nonzero()
    assert (result.hidden[1, 7:] > 0).all()
    assert trace.steps[-1].escape_mask[1].tolist() == [True, False]
    assert not trace.steps[-1].gate_scored_mask.any()
    result.hidden.sum().backward()
    assert early.logits[0].grad[0] != 0
    assert early.logits[0].grad[1] == 0
    assert vector.grad.abs().sum() > 0


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_learned_padding_merges_repeated_rows_and_preserves_escapes(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")

    cluster = _cluster(hops=1).float()
    cluster.entry_sampler = ScriptedSampler([0], [1.0])
    first, second = cluster.cluster.values()
    _Departures(first, [(2, 2, 0.75), (0, 0, 0.75), (1, 2, 0.25)])
    cluster.to(device)

    def expand_receiver(module, inputs, output):
        # The two arrivals for image 0 each uncover a different token.
        # Image 1 escapes. Image 2 also has a shorter branch at the first site.
        padding = torch.tensor(
            [
                [True, False, True, True, True],
                [True, True, False, True, True],
                [True, True, True, False, False],
            ],
            device=device,
        )
        hidden = nn.functional.pad(output.hidden, (0, 0, 0, 1), value=8.0)
        return replace(output, hidden=hidden, key_padding_mask=padding)

    original = torch.tensor(
        [
            [False, True, True, True],
            [False, True, False, True],
            [True, False, True, True],
        ],
        device=device,
    )
    hidden = torch.zeros(3, 4, 4, device=device, requires_grad=True)
    state = TransformerEncoderLayerState(hidden, key_padding_mask=original.clone())
    with second.nucleus.model.register_forward_hook(expand_receiver):
        result, trace = cluster(state, return_trace=True)

    expected = torch.tensor(
        [
            [False, False, False, True, True],
            [False, True, False, True, True],
            [True, False, True, False, False],
        ],
        device=device,
    )
    torch.testing.assert_close(result.key_padding_mask, expected)
    torch.testing.assert_close(state.key_padding_mask, original)
    values = hidden.new_tensor(
        [[0, 3.75, 1.25, 0, 0], [1, 0, 1, 0, 0], [0, 0.5, 0, 3.75, 6]]
    )
    torch.testing.assert_close(result.hidden, values[..., None].expand(-1, -1, 4))
    (step,) = trace.steps
    assert step.chosen_branch_indices.tolist() == [0, 0, 1]
    assert step.forced_halt_mask.tolist() == [True, False, True]
    result.hidden.sum().backward()
    assert hidden.grad[original].count_nonzero() == 0
    assert second.nucleus.model.shift.grad.item() == 7


def test_empty_winner_at_cap_bypasses_previous_act_mass(monkeypatch):
    cluster = _cluster(hops=1, minimum=1)
    first, second = cluster.cluster.values()
    early = _Scores(monkeypatch, first, [0.4])
    _Scores(monkeypatch, second)
    _Departures(first, [(0, 2, 0.75)])
    _Departures(second)
    state = TransformerEncoderLayerState(torch.zeros(1, 3, 4, dtype=torch.float64))
    result, trace = cluster(state, return_trace=True)
    torch.testing.assert_close(result.hidden, torch.full_like(result.hidden, 3.25))
    assert not trace.steps[0].forced_halt_mask.any()
    assert not trace.steps[0].halt_mask.any()
    assert trace.steps[0].escape_mask.tolist() == [[True, False]]
    result.hidden.sum().backward()
    assert early.logits[0].grad.item() == 0


def test_identical_predictors_match_cluster_act_and_reset_between_calls():
    legacy = _cluster(winner=False)
    owned = _cluster()
    with torch.no_grad():
        for parameter in legacy.halting_model.parameters():
            parameter.zero_()
    for site in owned.cluster.values():
        site.route_halting_model.load_state_dict(legacy.halting_model.state_dict())
    values = torch.arange(24, dtype=torch.float64).reshape(2, 3, 4)
    for cluster in (legacy, owned):
        for neuron in cluster.cluster.values():
            coordinates = neuron.terminal.neuron_connections.tolist()
            neuron.terminal.sampler = ScriptedSampler(
                [coordinates.index([2, 1, 1]), coordinates.index([1, 1, 1])],
                [0.75, 0.25],
            )
    reference = legacy(TransformerEncoderLayerState(values))
    for _ in range(2):
        result = owned(TransformerEncoderLayerState(values))
        torch.testing.assert_close(result.hidden, reference.hidden)
        result.hidden.sum().backward()
    first, second = owned.cluster.values()
    assert all(p.grad is None for p in first.route_halting_model.parameters())
    assert any(
        p.grad is not None and p.grad.abs().sum() > 0
        for p in second.route_halting_model.parameters()
    )
