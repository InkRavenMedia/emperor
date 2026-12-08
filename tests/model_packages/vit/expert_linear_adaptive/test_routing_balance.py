from dataclasses import replace

import pytest
import torch
from torch import nn
from torch.nn.functional import cross_entropy

from emperor.datasets.image.classification import MixedImageClassification, Mnist
from emperor.halting import HaltingHiddenStateModeOptions, SoftHaltingConfig
from emperor.neuron import TerminalRoutingTreeConfig, TerminalRoutingTreeDepthOptions
from emperor.transformer import TransformerEncoderLayerState
from models.catalog import model_package


def _routing_cluster(balance_weight, *, vector_beams=None, halting=False, y_capacity=1):
    package = model_package("vit/expert_linear_adaptive")
    values = package.runtime_defaults_spec.parse_overrides(
        {
            "cluster_flag": True,
            "image_patch_size": 14,
            "stack_num_layers": 1,
            "cluster_routing_mode": "LEARNED",
            "cluster_x_axis_total_neurons": 4,
            "cluster_y_axis_total_neurons": y_capacity,
            "cluster_initial_y_axis_total_neurons": 1,
            "cluster_terminal_top_k": 2,
            "cluster_max_steps": 1,
            "cluster_halting_flag": halting,
            "cluster_halting_ponder_cost_weight": 0.0,
        }
    )
    config = package.build_configuration(dataset=Mnist, config_overrides=values)
    cluster_config = replace(
        config.experiment_config.encoder_config,
        routing_balance_loss_weight=balance_weight,
    )
    if vector_beams is not None:
        cluster_config = replace(
            cluster_config, sequence_routing_mode=None, beam_width=vector_beams
        )
    cluster = cluster_config.build()
    with torch.no_grad():
        # Positive images select cells 2 and 1. Negative images select 3 and 4.
        entry = cluster.entry_sampler.router.model.layers[0].model
        entry.weight_params.zero_()
        entry.weight_params[0].copy_(torch.tensor([1.0, 2.0, -2.0, -1.0]))
        entry.bias_params.zero_()
        occupied_y = cluster.entry_coordinates[0, 1].item()
        for name, neuron in cluster.cluster.items():
            neuron.nucleus.model = nn.Identity()
            terminal = neuron.terminal
            layer = terminal.sampler.router.model.layers[0].model
            layer.weight_params.zero_()
            layer.bias_params.fill_(-5.0)
            for index, (x, y, z) in enumerate(terminal.neuron_connections.tolist()):
                if 1 <= x <= 4 and y == occupied_y and z == 1:
                    # The winner's terminal revisits its pair of physical cells.
                    scores = [1.0, 2.0, -1.0, -2.0]
                    if name == f"neuron_3_{occupied_y}_1":
                        scores = list(reversed(scores))
                    layer.bias_params[index] = scores[x - 1]
    return cluster


def _state(signs, upstream_loss=None):
    hidden = torch.zeros(len(signs), 2, 32)
    hidden[:, :, 0] = torch.tensor(signs)[:, None]
    return TransformerEncoderLayerState(hidden=hidden, loss=upstream_loss)


def test_global_balance_penalizes_collapsed_top_two_and_trains_both_routers():
    cluster = _routing_cluster(0.25)
    upstream = torch.tensor(0.375, requires_grad=True)
    balanced = cluster(_state([1, -1], upstream))
    collapsed, trace = cluster(_state([1, 1], upstream), return_trace=True)
    assert trace.entry_selected_coordinates[:, :, 0].tolist() == [[2, 1], [2, 1]]
    assert trace.steps[0].selected_coordinates[:, :, 0].tolist() == [[2, 1], [2, 1]]
    # Each destination has equal hard load for the mixed batch.
    torch.testing.assert_close(balanced.loss, upstream + 0.25)
    assert collapsed.loss > balanced.loss
    collapsed.loss.backward()
    torch.testing.assert_close(upstream.grad, torch.tensor(1.0))

    entry = cluster.entry_sampler.router.model.layers[0].model
    assert torch.all(entry.bias_params.grad[:2] > 0)
    assert torch.all(entry.bias_params.grad[2:] < 0)
    terminal = cluster.cluster["neuron_2_1_1"].terminal
    valid = (terminal.neuron_connections[:, 1:] == 1).all(dim=1)
    grad = terminal.sampler.router.model.layers[0].model.bias_params.grad
    assert torch.all(grad[valid][:2] > 0)
    assert grad[valid][2] < 0
    torch.testing.assert_close(grad[~valid], torch.zeros_like(grad[~valid]))


@pytest.mark.parametrize("escape_count", [1, 2])
def test_escape_branches_contribute_no_visits_or_dense_mass(escape_count):
    cluster = _routing_cluster(1.0)
    terminal = cluster.cluster["neuron_2_1_1"].terminal
    layer = terminal.sampler.router.model.layers[0].model
    # The first two offsets leave this one-dimensional grid.
    with torch.no_grad():
        layer.bias_params[:escape_count].fill_(4.0)
    result, trace = cluster(_state([1]), return_trace=True)
    real_terminal_visits = 2 - escape_count
    assert trace.steps[0].valid_mask.sum().item() == real_terminal_visits

    entry_mass = torch.softmax(torch.tensor([1.0, 2.0, -2.0, -1.0]), dim=0)
    terminal_mass = torch.zeros(4)
    terminal_mass[:3] = torch.softmax(torch.tensor([1.0, 2.0, -1.0]), dim=0)
    hard_visits = torch.tensor([1.0, 1.0 + real_terminal_visits, 0.0, 0.0])
    total_visits = hard_visits.sum()
    dense_mass = (2 * entry_mass + real_terminal_visits * terminal_mass) / total_visits
    expected = 4 * torch.dot(hard_visits / total_visits, dense_mass)
    torch.testing.assert_close(result.loss, expected)


def test_halted_image_contributes_its_entry_visits_only(monkeypatch):
    cluster = _routing_cluster(1.0, halting=True)
    monkeypatch.setattr(
        cluster.halting_model.halting_gate_model,
        "forward_hidden",
        lambda hidden: torch.stack((-10 * hidden[:, 0], 10 * hidden[:, 0]), dim=1),
    )
    result, trace = cluster(_state([1, -1]), return_trace=True)
    assert trace.entry_halt_mask.tolist() == [True, False]
    assert trace.steps[0].valid_mask.tolist() == [[False, False], [True, True]]
    positive = torch.tensor([1.0, 2.0, -2.0, -1.0])
    entry_mass = positive.softmax(0) + (-positive).softmax(0)
    terminal_mass = torch.zeros(4)
    terminal_mass[1:] = torch.tensor([-1.0, 2.0, 1.0]).softmax(0)
    visited_fraction = torch.tensor([1.0, 1.0, 2.0, 2.0]) / 6
    expected = 4 * torch.dot(visited_fraction, (entry_mass + terminal_mass) / 3)
    torch.testing.assert_close(result.loss, expected)


def test_sparse_grid_excludes_missing_cells_and_off_grid_aliases():
    # One occupied row in a 4×3×1 capacity. (2,1,1) is empty. (2,1,2) falls
    # outside z but would flatten to the same ID as the live cell (2,2,1).
    cluster = _routing_cluster(1.0, y_capacity=3)
    assert len(cluster.cluster) == 4 and "neuron_2_1_1" not in cluster.cluster
    terminal = cluster.cluster["neuron_2_2_1"].terminal
    offsets = terminal.neuron_connections.tolist()
    layer = terminal.sampler.router.model.layers[0].model
    with torch.no_grad():
        layer.bias_params[offsets.index([2, 1, 1])] = 10000
        layer.bias_params[offsets.index([2, 1, 2])] = 9999
    result, trace = cluster(_state([1]), return_trace=True)
    assert trace.steps[0].selected_coordinates.tolist() == [[[2, 1, 1], [2, 1, 2]]]
    assert trace.steps[0].escape_mask.all()
    entry_mass = torch.softmax(torch.tensor([1.0, 2.0, -2.0, -1.0]), dim=0)
    torch.testing.assert_close(result.loss, 4 * entry_mass[:2].sum() / 2)


def test_zero_balance_preserves_upstream_loss_and_router_outputs():
    disabled = _routing_cluster(0.0)
    enabled = _routing_cluster(0.25)
    enabled.load_state_dict(disabled.state_dict())
    state = _state([1, -1], torch.tensor(0.375))
    baseline = disabled(state)
    treatment = enabled(state)
    torch.testing.assert_close(baseline.loss, state.loss)
    torch.testing.assert_close(treatment.hidden, baseline.hidden)
    torch.testing.assert_close(treatment.loss, baseline.loss + 0.25)


def test_mixed_image_training_step_adds_cluster_loss_once():
    package = model_package("vit/expert_linear_adaptive")
    config = package.build_configuration(
        dataset=MixedImageClassification,
        config_overrides={
            "cluster_flag": True,
            "image_patch_size": 16,
            "stack_num_layers": 1,
        },
    )
    classifier = package.build_model(config)
    cluster = _routing_cluster(0.25)
    classifier.encoder.transformer = cluster
    with torch.no_grad():
        entry = cluster.entry_sampler.router.model.layers[0].model
        entry.weight_params.zero_()
        entry.bias_params.copy_(torch.tensor([1.0, 2.0, -2.0, -1.0]))
    predictions = []
    classifier.encoder.register_forward_hook(
        lambda _, args, out: predictions.append(out)
    )
    sources = torch.tensor([0, 3])
    labels = torch.tensor([7, 73])
    loss = classifier.training_step((torch.zeros(2, 3, 32, 32), sources, labels), 0)
    ((logits, auxiliary),) = predictions
    task_loss = cross_entropy(logits[:, :5], sources) + cross_entropy(
        logits[:, 5:], labels
    )
    assert auxiliary > 0.25  # Both images took the same pair.
    torch.testing.assert_close(loss, task_loss + auxiliary)
    loss.backward()
    assert torch.all(entry.bias_params.grad[2:] < 0)


@pytest.mark.parametrize("beam_width", [1, 2])
def test_vector_routing_balance_preserves_dispatch_and_trains_routers(beam_width):
    baseline = _routing_cluster(0.0, vector_beams=beam_width)
    treatment = _routing_cluster(0.25, vector_beams=beam_width)
    treatment.load_state_dict(baseline.state_dict())
    visits = []
    outputs = []
    for cluster in (baseline, treatment):
        batch_visits = []
        for name, neuron in cluster.cluster.items():
            neuron.nucleus.register_forward_pre_hook(
                lambda _, args, name=name, visits=batch_visits: visits.append(
                    (name, args[0].size(0))
                )
            )
        outputs.append(cluster(_state([1, 1]).hidden[:, 0]))
        visits.append(batch_visits)
    assert visits[0] and visits[0] == visits[1]
    output, loss = outputs[1]
    torch.testing.assert_close(output, outputs[0][0])
    assert torch.isfinite(loss) and loss > outputs[0][1]
    loss.backward()
    entry_gradient = treatment.entry_sampler.router.model.layers[
        0
    ].model.bias_params.grad
    assert torch.all(entry_gradient[2:] < 0)
    terminal = treatment.cluster["neuron_2_1_1"].terminal
    terminal_gradient = terminal.sampler.router.model.layers[0].model.bias_params.grad
    assert torch.isfinite(terminal_gradient).all()
    assert torch.any(terminal_gradient != 0)


class _ScaleTokens(nn.Module):
    def __init__(self, value):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(value))

    def forward(self, state):
        return replace(state, hidden=state.hidden * self.scale)


@pytest.mark.parametrize("soft_halting", [False, True])
def test_sequence_beams_keep_each_path_tokens_masks_and_gradients(soft_halting):
    model = _routing_cluster(0.0)
    halting = (
        SoftHaltingConfig(
            input_dim=32,
            threshold=0.999,
            min_steps=1,
            ponder_cost_weight=0.01,
            hidden_state_mode=HaltingHiddenStateModeOptions.RAW,
        )
        if soft_halting
        else None
    )
    cluster = replace(
        model.cfg,
        x_axis_total_neurons=2,
        entry_sampler_config=None,
        beam_width=2,
        sequence_preserve_positions=True,
        halting_config=halting,
    ).build()
    with torch.no_grad():
        entry = cluster.entry_sampler.router.model.layers[0].model
        entry.weight_params.zero_()
        entry.bias_params.copy_(torch.tensor([0.75, 0.25]).log())
        for x, neuron in enumerate(cluster.cluster.values(), 1):
            neuron.nucleus.model = _ScaleTokens(float(x + 1))
            terminal = neuron.terminal
            layer = terminal.sampler.router.model.layers[0].model
            layer.weight_params.zero_()
            layer.bias_params.fill_(-1000)
            index = terminal.neuron_connections.tolist().index([x, 1, 1])
            layer.bias_params[index] = 0

    attention = torch.tensor(
        [[[False, True], [False, False]], [[False, False], [True, False]]]
    )
    padding = torch.tensor([[False, True], [True, False]])
    state = TransformerEncoderLayerState(
        hidden=torch.randn(2, 2, 32, requires_grad=True),
        key_padding_mask=padding,
        attention_mask=attention,
    )
    result = cluster(state)
    expected_scale = 0.75 * 3 + 0.25 * 6 if soft_halting else 0.75 * 4 + 0.25 * 9
    expected = state.hidden.masked_fill(padding.unsqueeze(-1), 0) * expected_scale
    torch.testing.assert_close(result.hidden, expected)
    torch.testing.assert_close(result.key_padding_mask, padding)
    torch.testing.assert_close(result.attention_mask, attention)
    (result.hidden.square().sum() + result.loss).backward()
    assert torch.count_nonzero(entry.bias_params.grad) == 2
    for neuron in cluster.cluster.values():
        assert neuron.nucleus.model.scale.grad.abs() > 0


def test_learned_sequence_beams_use_the_native_terminal_routing_tree():
    model = _routing_cluster(0.0)
    nucleus = model.cfg.neuron_config
    routing_tree = TerminalRoutingTreeConfig(
        depth=TerminalRoutingTreeDepthOptions.TWO,
        direction_branch_counts=(3,),
        direction_top_k=(2,),
    )
    terminal = replace(nucleus.terminal_config, routing_tree_config=routing_tree)
    cluster = replace(
        model.cfg,
        beam_width=2,
        neuron_config=replace(nucleus, terminal_config=terminal),
    ).build()
    routed_batches = []
    for neuron in cluster.cluster.values():
        neuron.terminal.register_forward_pre_hook(
            lambda _, args: routed_batches.append(args[0].shape)
        )
    with pytest.raises(NotImplementedError, match="beam_width"):
        cluster(_state([1, -1]), return_trace=True)
    state = cluster(_state([1, -1]))
    assert routed_batches and all(shape[-1] == 32 for shape in routed_batches)
    assert state.hidden.shape == (2, 2, 32)
    assert torch.isfinite(state.hidden).all()
    assert torch.isfinite(state.loss)
