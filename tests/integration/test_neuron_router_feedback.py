import pytest
import torch

from emperor.layers import LastLayerBiasOptions
from emperor.neuron import LocalLearningBatch, NeuronUpdateOptions
from emperor.sampler import (
    BranchRouterConfig,
    CentroidRouterConfig,
    PriceSelectionConfig,
    SinkhornSelectionConfig,
)
from emperor.transformer import TransformerEncoderLayerState
from unit.test_neuron import NeuronTestCase
from unit.test_neuron_local_routing import _branching_cluster


def _check_receiver_feedback(model, left, right):
    hidden = torch.eye(4, dtype=torch.double)[:2, None, :].expand(-1, 4, -1)
    with LocalLearningBatch.capture() as recording:
        result, trace = model(TransformerEncoderLayerState(hidden), return_trace=True)
        local = recording.loss()
    (local + result.hidden.square().mean()).backward()
    assert trace.exit_coordinates[:, 0].tolist() == [1, 3]
    for receiver in (left, right):
        gradient = receiver.nucleus.model.gain.grad
        assert gradient is not None and torch.isfinite(gradient) and gradient != 0
    assert recording.supervise() == (2 if left.updates is not None else 0)
    LocalLearningBatch.require_closed(model)
    return trace


@pytest.mark.training
@pytest.mark.parametrize("policy", list(NeuronUpdateOptions))
@pytest.mark.parametrize(
    "selection",
    [
        pytest.param(PriceSelectionConfig(iterations=1), id="price"),
        pytest.param(SinkhornSelectionConfig(probability=0.0), id="ordinary"),
        pytest.param(
            SinkhornSelectionConfig(probability=1.0, temperature=1.0), id="transport"
        ),
    ],
)
def test_only_transport_disconnects_the_sender_projection(policy, selection):
    torch.manual_seed(47)
    model, sender, left, right, _, slots = _branching_cluster(2, update_option=policy)
    sampler = NeuronTestCase().sampler_config(top_k=2)
    sampler.normalize_probabilities_flag = True
    sampler.selection_config = selection
    sender.terminal.sampler = sampler.build().double()
    layer = sender.terminal.sampler.router.model.layers[0].model
    with torch.no_grad():
        layer.weight_params.zero_()
        layer.bias_params.zero_()
        # Alongside the two target receivers, give a self-route and an escape high scores.
        layer.weight_params[0, slots[0]] = 3.0
        layer.weight_params[0, slots[2]] = 1.0
        layer.weight_params[0, slots[1]] = 0.5
        layer.weight_params[1, slots[1]] = 3.0
        layer.weight_params[1, 0] = 1.0
        layer.weight_params[1, slots[0]] = 0.5

    _check_receiver_feedback(model, left, right)
    gradient = layer.weight_params.grad
    if isinstance(selection, SinkhornSelectionConfig) and selection.probability == 1:
        assert gradient is None
    else:
        assert gradient is not None and gradient.norm() > 0


@pytest.mark.training
@pytest.mark.parametrize("policy", list(NeuronUpdateOptions))
def test_receiver_feedback_reaches_branch_node_projections(policy):
    torch.manual_seed(47)
    model, sender, left, right, _, slots = _branching_cluster(2, update_option=policy)
    sampler = NeuronTestCase().sampler_config(top_k=2)
    sampler.normalize_probabilities_flag = True
    projection = sampler.router_config.model_config
    projection.last_layer_bias_option = LastLayerBiasOptions.DISABLED
    sampler.router_config = BranchRouterConfig(
        input_dim=4,
        num_experts=sampler.num_experts,
        noisy_topk_flag=False,
        model_config=projection,
    )
    sender.terminal.sampler = sampler.build().double()
    router = sender.terminal.sampler.router
    weights = router.model.layers[0].model.weight_params
    with torch.no_grad():
        weights.zero_()
        # Follow the two desired leaf addresses back to the root in breadth-first order.
        for row, slot in enumerate(slots[:2]):
            node = 31 + slot
            while node:
                parent = (node - 1) // 2
                weights[row, parent] = -2.0 if node % 2 else 2.0
                node = parent

    _check_receiver_feedback(model, left, right)
    assert weights.grad is not None and weights.grad.norm() > 0
    assert (router.anchors.steps == 1).all()


@pytest.mark.training
@pytest.mark.parametrize("policy", list(NeuronUpdateOptions))
def test_signed_centroid_routes_train_both_receivers_without_router_parameters(policy):
    torch.manual_seed(47)
    model, sender, left, right, _, slots = _branching_cluster(2, update_option=policy)
    sampler = NeuronTestCase().sampler_config(top_k=2)
    sampler.router_config = CentroidRouterConfig(
        input_dim=4, num_experts=sampler.num_experts, noisy_topk_flag=False
    )
    sender.terminal.sampler = sampler.build().double()
    router = sender.terminal.sampler.router
    assert not list(router.parameters())
    state = router.state
    # Bias selects the two live receivers despite their negative cosine scores.
    initial = state.centroids.new_tensor([[-0.6, -0.8], [-0.8, -0.6]])
    state.centroids[slots[:2], :2] = initial
    state.bias[slots[:2]] = 1.0

    trace = _check_receiver_feedback(model, left, right)
    torch.testing.assert_close(trace.steps[0].probabilities, initial[:1].expand(2, -1))
    torch.testing.assert_close(state.bias[slots[:2]], initial.new_full((2,), 0.999))
    assert not torch.equal(state.centroids[slots[:2], :2], initial)
