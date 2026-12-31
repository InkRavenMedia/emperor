"""One sender routes the same signal to a frozen and a trainable neighbor."""

import math

import pytest
import torch

from emperor.linears import LinearLayerConfig
from emperor.neuron import NeuronClusterConfig, NeuronRegionConfig, NucleusConfig
from unit.test_neuron import NeuronTestCase


def two_branches(*, detach: bool):
    fixtures = NeuronTestCase()
    neuron = fixtures.neuron_config()
    neuron.nucleus_config = NucleusConfig(
        LinearLayerConfig(input_dim=4, output_dim=4, bias_flag=False)
    )
    cluster = NeuronClusterConfig(
        x_axis_total_neurons=3,
        y_axis_total_neurons=1,
        z_axis_total_neurons=1,
        max_steps=1,
        entry_sampler_config=fixtures.sampler_config(num_experts=3, top_k=1),
        neuron_config=neuron,
        nucleus_regions=(
            NeuronRegionConfig(
                (1, 1, 1),
                (1, 1, 1),
                neuron.nucleus_config,
                freeze_after_batches=1,
                detach_frozen_output=detach,
            ),
        ),
    ).build()
    frozen, sender, trainable = cluster.cluster.values()
    with torch.no_grad():
        frozen.processed_batches.fill_(1)
        sender.nucleus.model.weight_params.copy_(torch.eye(4))
        frozen.nucleus.model.weight_params.copy_(3 * torch.eye(4))
        trainable.nucleus.model.weight_params.copy_(2 * torch.eye(4))

        # The real routers train, but their zero weights remove any extra
        # input derivative from the gates on this first backward pass.
        entry = cluster.entry_sampler.router.model.layers[0].model
        router = sender.terminal.sampler.router.model.layers[0].model
        for projection in (entry, router):
            projection.weight_params.zero_()
            projection.bias_params.fill_(-1000)
        entry.bias_params[cluster.entry_coordinates.tolist().index([2, 1, 1])] = 0
        choices = sender.terminal.neuron_connections.tolist()
        router.bias_params[choices.index([1, 1, 1])] = math.log(3)
        router.bias_params[choices.index([3, 1, 1])] = 0
    return cluster


def backward_through_both(cluster):
    source = torch.tensor([[1.0, 2.0, 3.0, 4.0]], requires_grad=True)
    output, auxiliary, trace = cluster(source, return_trace=True)
    assert trace.entry_selected_coordinates.tolist() == [[[2, 1, 1]]]
    (step,) = trace.steps
    assert step.selected_coordinates.tolist() == [[[1, 1, 1], [3, 1, 1]]]
    assert step.valid_mask.all()
    torch.testing.assert_close(step.probabilities, torch.tensor([[0.75, 0.25]]))
    torch.testing.assert_close(output, source * 2.75)
    (output.sum() + auxiliary).backward()
    frozen, sender, trainable = cluster.cluster.values()
    assert all(parameter.grad is None for parameter in frozen.parameters())
    assert frozen.processed_batches.item() == 2
    router = sender.terminal.sampler.router.model.layers[0].model
    slot = sender.terminal.neuron_connections.tolist().index([1, 1, 1])
    torch.testing.assert_close(router.bias_params.grad[slot], torch.tensor(1.875))
    torch.testing.assert_close(
        trainable.nucleus.model.weight_params.grad,
        source.detach().T.expand(4, 4) * 0.25,
    )
    return source.grad, sender.nucleus.model.weight_params.grad


def test_frozen_neighbor_keeps_its_input_gradient_unless_explicitly_detached():
    connected, sender = backward_through_both(two_branches(detach=False))
    detached, sender_detached = backward_through_both(two_branches(detach=True))
    # 0.25 * 2 returns through the trainable neighbor in both cases.
    # Only the connected case adds 0.75 * 3 from the frozen neighbor.
    torch.testing.assert_close(detached, torch.full((1, 4), 0.5))
    torch.testing.assert_close(connected - detached, torch.full((1, 4), 2.25))
    rows = torch.arange(1.0, 5.0).unsqueeze(1).expand(4, 4)
    torch.testing.assert_close(sender_detached, rows * 0.5)
    torch.testing.assert_close(sender - sender_detached, rows * 2.25)


@pytest.mark.training
@pytest.mark.parametrize("detach, sender_gradient", [(False, 2.75), (True, 0.5)])
def test_one_sgd_step_updates_only_the_sender_and_trainable_neighbor(
    detach, sender_gradient
):
    cluster = two_branches(detach=detach)
    frozen, sender, trainable = cluster.cluster.values()
    before = [p.detach().clone() for p in frozen.parameters()]
    # Nonzero decay would move the frozen matrix even with a zero gradient.
    optimizer = torch.optim.SGD(cluster.parameters(), lr=0.125, weight_decay=0.5)
    backward_through_both(cluster)
    optimizer.step()
    for parameter, saved in zip(frozen.parameters(), before, strict=True):
        torch.testing.assert_close(parameter, saved, atol=0, rtol=0)
    assert sender.nucleus.model.weight_params[0, 0].item() == pytest.approx(
        1 - 0.125 * (sender_gradient + 0.5)
    )
    assert trainable.nucleus.model.weight_params[0, 0].item() == pytest.approx(
        2 - 0.125 * (0.25 + 1)
    )
