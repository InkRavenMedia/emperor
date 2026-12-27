import pytest
import torch

from emperor.neuron import (
    TerminalConfig,
    TerminalConnectionShapeOptions,
    TerminalRangeOptions,
)
from emperor.sampler import RoutingBatch, SignBalanceConfig
from support.sampler import sampler_config


def terminal(config, k=2, **overrides):
    sampler = sampler_config(
        num_experts=27, top_k=k, balancing_config=config, **overrides
    )
    return TerminalConfig(
        input_dim=27,
        sampler_config=sampler,
        connection_shape=TerminalConnectionShapeOptions.BOX,
        x_axis_position=1,
        y_axis_position=1,
        z_axis_position=1,
        xy_axis_range=TerminalRangeOptions.ONE,
        z_axis_range=TerminalRangeOptions.ONE,
    ).build()


def test_sign_ranks_with_bias_but_uses_live_unbiased_gates():
    model = terminal(SignBalanceConfig(gain=0.1))
    inputs = torch.logit(
        torch.tensor([[0.65, 0.5, 0.4] + [0.01] * 24])
    ).requires_grad_()
    _, gates, coords, loss = model(inputs)
    assert loss.item() == 0
    torch.testing.assert_close(coords[0], model.neuron_connections[[0, 1]])
    torch.testing.assert_close(gates, torch.tensor([[0.65, 0.5]]))
    _, gates, coords, _ = model(inputs)
    torch.testing.assert_close(coords[0], model.neuron_connections[[0, 2]])
    torch.testing.assert_close(gates, torch.tensor([[0.65, 0.4]]))
    gates.sum().backward()
    torch.testing.assert_close(
        inputs.grad, torch.tensor([[0.65 * 0.35, 0, 0.24] + [0.0] * 24])
    )


def test_full_order_and_recomputation():
    from torch.utils.checkpoint import checkpoint

    from emperor.sampler import RoutingBatch

    model = sampler_config(
        num_experts=3, top_k=3, balancing_config=SignBalanceConfig()
    ).build()
    x = torch.tensor([[0.1, 0.9, 0.4]], requires_grad=True)
    values, indices, _, _ = model.sample_probabilities_and_indices(x)
    assert indices is None
    torch.testing.assert_close(values, x.sigmoid())

    model = sampler_config(
        num_experts=3, top_k=2, balancing_config=SignBalanceConfig(gain=1.0)
    ).build()
    with RoutingBatch.collect():
        values = checkpoint(
            model.sample_probabilities_and_indices, x, use_reentrant=False
        )[0]
        values.sum().backward()
    expected = x.sigmoid() * (1 - x.sigmoid())
    expected[:, 0] = 0
    torch.testing.assert_close(x.grad, expected)
    torch.testing.assert_close(
        model.sampler_model.balance.bias, torch.tensor([1.0, -1.0, -1.0])
    )
    with pytest.raises(RuntimeError, match="RoutingBatch"):
        checkpoint(model.sample_probabilities_and_indices, x, use_reentrant=False)[
            0
        ].sum().backward()


def test_failed_window_and_eval_are_read_only():
    model = terminal(SignBalanceConfig(), k=3)
    x = torch.ones(3, 27)
    with pytest.raises(RuntimeError, match="observer"):
        model(x, observe_routes=broken_observer)
    model.eval()(x)
    torch.testing.assert_close(
        model.sampler.sampler_model.balance.bias, torch.zeros(27)
    )


def broken_observer(*args):
    raise RuntimeError("observer")


def test_integral_low_traffic_and_padding():
    from emperor.sampler import IntegralBalanceConfig

    model = sampler_config(
        top_k=1, balancing_config=IntegralBalanceConfig(gain=0.001)
    ).build()
    x = torch.eye(4, requires_grad=True)
    mask = torch.tensor([[1], [0], [0], [0]])
    for offset, bias in [(0, [-3, 1, 1, 1]), (1, [-2, -2, 2, 2])]:
        gates, _, _, _ = model.sample_probabilities_and_indices(
            x.roll(-offset, 0), mask
        )
        torch.testing.assert_close(gates, x.softmax(1)[0, 0] * mask.flatten())
        torch.testing.assert_close(
            model.sampler_model.balance.bias, torch.tensor(bias) * 0.001
        )
        model.sample_probabilities_and_indices(x, torch.zeros_like(mask))
    actual = terminal(IntegralBalanceConfig())
    actual(torch.ones(1, 27))
    assert actual.sampler.sampler_model.balance.bias[0] < 0


def test_gated_derivative_worsening_and_crossing():
    from emperor.sampler import GatedBalanceConfig

    model = sampler_config(
        num_experts=3, top_k=1, balancing_config=GatedBalanceConfig()
    ).build()
    for rows, expected in [
        ([0, 0, 0, 1, 1, 2], [-3, 0, 3]),
        ([0, 0, 0, 0, 1, 2], [-11, 4, 7]),
        ([0, 1, 1, 1, 2, 2], [-8, 1, 7]),
    ]:
        model.sample_probabilities_and_indices(torch.eye(3)[rows] * 4)
        torch.testing.assert_close(
            model.sampler_model.balance.bias, torch.tensor(expected) * 0.001
        )
    x = torch.linspace(-1.0, 1.0, 27).reshape(1, -1).requires_grad_()
    _, gates, _, _ = terminal(GatedBalanceConfig(), normalize_probabilities_flag=True)(
        x
    )
    expected_scores = x[:, [26, 25]].sigmoid()
    expected_gate = expected_scores[:, 0] / expected_scores.sum(1)
    torch.testing.assert_close(
        torch.autograd.grad(gates[0, 0], x)[0], torch.autograd.grad(expected_gate, x)[0]
    )


@pytest.mark.parametrize("square_root,second", [(False, 0.003), (True, 0.00341421356)])
def test_decay_counter_resume(square_root, second):
    from emperor.sampler import DecayBalanceConfig

    cfg = DecayBalanceConfig(square_root=square_root)
    x = torch.eye(3)[[0, 0, 0, 0, 1, 1]] * 5
    sampler = sampler_config(num_experts=3, top_k=1, balancing_config=cfg)
    model = sampler.build()
    model.sample_probabilities_and_indices(x)
    restored = sampler.build()
    restored.load_state_dict(model.state_dict(), strict=True)
    for check in (model, restored):
        check.eval().sample_probabilities_and_indices(x)
        check.train().sample_probabilities_and_indices(x[:0])
        check.sample_probabilities_and_indices(x)
        torch.testing.assert_close(
            check.sampler_model.balance.bias, torch.tensor([-second, 0, second])
        )
        assert check.sampler_model.balance.steps.item() == 2
    assert terminal(cfg)(torch.ones(2, 27))[1].shape == (2, 2)


def test_integral_half_precision_counts():
    from emperor.sampler import IntegralBalanceConfig

    sampler = (
        sampler_config(
            num_experts=64, top_k=1, balancing_config=IntegralBalanceConfig()
        )
        .build()
        .half()
    )
    sampler.sample_probabilities_and_indices(torch.ones(1024, 64, dtype=torch.float16))
    torch.testing.assert_close(
        sampler.sampler_model.balance.bias[0], torch.tensor(-0.063)
    )


def test_histogram_interpolation_and_replacement():
    from emperor.sampler import HistogramBalanceConfig

    cfg = HistogramBalanceConfig(bins=8)
    model = sampler_config(num_experts=2, top_k=1, balancing_config=cfg).build()
    x = torch.logit(torch.tensor([[0.8, 0.4], [0.9, 0.3]]))
    for value in [0.3125, 0.1640625]:
        model.sample_probabilities_and_indices(x)
        torch.testing.assert_close(
            model.sampler_model.balance.bias, torch.tensor([-value, value])
        )
    model = terminal(cfg, k=3, normalize_probabilities_flag=True)
    _, gates, _, _ = model(torch.eye(27)[:4])
    torch.testing.assert_close(gates.sum(1), torch.ones(4))
    with pytest.raises(ValueError):
        HistogramBalanceConfig(bins=0)


def test_eqb_bfloat16_margins_and_no_injection():
    from emperor.sampler import ExactBalanceConfig

    cfg = ExactBalanceConfig()
    model = sampler_config(num_experts=2, top_k=1, balancing_config=cfg).build()
    x = torch.tensor([[2.003, 0.0], [1.0, 0.0]], requires_grad=True)
    for expected in [1.0, 0.5]:
        (gates, ids, _, loss), logits = model.sample_with_routing_logits(x)
        assert logits is x and not loss.requires_grad
        torch.testing.assert_close(
            model.sampler_model.balance.bias, torch.tensor([-expected, expected])
        )
        reference = x.sigmoid().gather(1, ids[:, None])
        torch.testing.assert_close(
            torch.autograd.grad(gates.sum(), x)[0],
            torch.autograd.grad(reference.sum(), x)[0],
        )
    model = terminal(cfg, k=3)
    _, gates, coords, _ = model(torch.zeros(1, 27))
    torch.testing.assert_close(gates, torch.full((1, 3), 0.5))
    torch.testing.assert_close(coords[0], model.neuron_connections[:3])
    with pytest.raises(ValueError, match="unnormalized"):
        terminal(cfg, normalize_probabilities_flag=True)


def test_price_assignment_iterations_and_eval():
    from emperor.sampler import PriceSelectionConfig

    scores = (
        torch.tensor([[10, 3, 2, 1], [9, 4, 2, 1], [7, 5, 3, 1]], dtype=torch.float64)
        / 16
    )
    x = scores.log().requires_grad_()
    for iterations, expected in enumerate(
        [[7, 2, 0, 0], [7, 2, 1, 0], [8, 3, 1, 0]], 1
    ):
        cfg = PriceSelectionConfig(iterations=iterations)
        model = sampler_config(selection_config=cfg).build().double()
        gates, ids, _, _ = model.sample_probabilities_and_indices(x)
        prices = model.sampler_model.selection.prices
        torch.testing.assert_close(prices, x.new_tensor(expected) / 16)
        torch.testing.assert_close(gates, scores.gather(1, ids))
        reference = x.softmax(dim=1).gather(1, ids)
        torch.testing.assert_close(
            torch.autograd.grad(gates.sum(), x)[0],
            torch.autograd.grad(reference.sum(), x)[0],
        )
        model.eval().sample_probabilities_and_indices(x.flip(1))
        torch.testing.assert_close(prices, x.new_tensor(expected) / 16)
    assert terminal(None, k=3, selection_config=cfg)(torch.eye(27)[:4])[1].shape == (
        4,
        3,
    )
    with pytest.raises(ValueError, match="combine"):
        terminal(SignBalanceConfig(), selection_config=cfg)


def test_selective_transport_detached_and_eval_live():
    from emperor.sampler import SinkhornSelectionConfig

    x = torch.tensor([[9.0, 1.0], [9.0, 4.0]]).log().requires_grad_()
    cfg = SinkhornSelectionConfig(probability=1.0, temperature=1.0)
    sampler = sampler_config(
        num_experts=2, selection_config=cfg, normalize_probabilities_flag=True
    ).build()
    gates, ids, _, _ = sampler.sample_probabilities_and_indices(x)
    assert ids is None and not gates.requires_grad
    torch.testing.assert_close(
        gates, torch.tensor([[2.0, 1.0], [1.0, 2.0]]) / 3, atol=0.0001, rtol=0
    )
    live = sampler.eval().sample_probabilities_and_indices(x)[0]
    torch.testing.assert_close(live, x.softmax(1))
    live[0, 0].backward()
    torch.testing.assert_close(x.grad, torch.tensor([[0.09, -0.09], [0.0, 0.0]]))
    model = terminal(None, k=3, selection_config=cfg, normalize_probabilities_flag=True)
    _, gates, _, _ = model(torch.eye(27)[:2].requires_grad_())
    assert not gates.requires_grad
    torch.testing.assert_close(gates.sum(1), torch.ones(2))


def test_price_repeated_sender_uses_staged_prices():
    from emperor.sampler import PriceSelectionConfig, RoutingBatch

    scores = (
        torch.tensor([[10, 3, 2, 1], [9, 4, 2, 1], [7, 5, 3, 1]], dtype=torch.float64)
        / 16
    )
    model = (
        sampler_config(selection_config=PriceSelectionConfig(iterations=1))
        .build()
        .double()
    )
    with RoutingBatch.collect():
        for _ in range(2):
            model.sample_probabilities_and_indices(scores.log())
    torch.testing.assert_close(
        model.sampler_model.selection.prices, scores.new_tensor([7, 2, 1, 0]) / 16
    )


def test_branch_anchor_leaf_and_projection_gradients():
    from emperor.linears import LinearLayerConfig
    from emperor.sampler import BranchRouterConfig

    config = BranchRouterConfig(
        input_dim=1,
        num_experts=4,
        noisy_topk_flag=False,
        model_config=LinearLayerConfig(bias_flag=False),
    )
    sampler = sampler_config(top_k=1, router_config=config).build().double()
    weight = next(sampler.router.parameters())
    directions = torch.tensor([3.0, 9.0, 9.0], dtype=torch.float64).log()
    with torch.no_grad():
        weight.copy_(directions.reshape_as(weight))
    x = torch.tensor([[-1.0], [1.0]], dtype=torch.float64)
    gates, ids, _, _ = sampler.sample_probabilities_and_indices(x)
    torch.testing.assert_close(gates, x.new_tensor([9 / 16, 9 / 16]))
    assert ids.tolist() == [0, 3]
    gates[0].backward()
    torch.testing.assert_close(
        weight.grad.flatten(), x.new_tensor([9 / 64, 9 / 128, 0.0])
    )
    torch.testing.assert_close(
        sampler.router.anchors.mean_scores,
        x.new_tensor([0, -3.0, 3.0]).sign() * directions[0],
    )
    sampler.eval()
    torch.testing.assert_close(
        sampler.sample_probabilities_and_indices(x[:1])[0], gates[:1]
    )
    cfg = BranchRouterConfig(
        input_dim=27,
        num_experts=27,
        noisy_topk_flag=False,
        model_config=LinearLayerConfig(bias_flag=False),
    )
    model = terminal(None, k=3, router_config=cfg, normalize_probabilities_flag=True)
    _, gates, coords, _ = model(torch.eye(27))
    assert gates.shape == (27, 3)
    assert coords.min() >= 0 and coords.max() < 3
    torch.testing.assert_close(gates.sum(1), torch.ones(27))


def test_centroid_signed_live_gate_raw_ema_and_empty_centers():
    from emperor.sampler import CentroidRouterConfig

    cfg = CentroidRouterConfig(input_dim=2, num_experts=3, noisy_topk_flag=False)
    model = sampler_config(num_experts=3, router_config=cfg).build()
    assert not list(model.parameters())
    state = model.router.state
    initial = torch.tensor([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]])
    state.centroids.copy_(initial)
    x = torch.tensor([[3.0, 4.0], [4.0, 3.0]], requires_grad=True)
    (weights, ids, _, loss), scores = model.sample_with_routing_logits(x)
    torch.testing.assert_close(weights, torch.tensor([[0.8, 0.6], [0.8, 0.6]]))
    assert ids.tolist() == [[1, 0], [0, 1]]
    torch.testing.assert_close(scores[:, 2], torch.tensor([-0.6, -0.8]))
    torch.testing.assert_close(
        state.centroids, torch.tensor([[1.025, 0.035], [0.035, 1.025], [-1.0, 0.0]])
    )
    torch.testing.assert_close(state.bias, torch.tensor([-0.001, -0.001, 0.001]))
    assert loss.item() == 0
    reference = (x / x.norm(dim=1, keepdim=True)).sum()
    torch.testing.assert_close(
        torch.autograd.grad(weights.sum(), x)[0], torch.autograd.grad(reference, x)[0]
    )
    cfg = CentroidRouterConfig(input_dim=27, num_experts=27, noisy_topk_flag=False)
    router = terminal(None, k=3, router_config=cfg)
    x = torch.eye(27)[:2]
    assert router(x)[1].count_nonzero() == 0
    assert router.sampler.router.state.centroids.count_nonzero() == 6


@pytest.mark.parametrize("policy", ["branch", "price", "sinkhorn"])
def test_causal_attention_rejects_batch_coupled_routes(policy):
    from dataclasses import fields

    from emperor.sampler import (
        BranchRouterConfig,
        PriceSelectionConfig,
        SinkhornSelectionConfig,
    )
    from unit.test_attention_mixture_of_attention_heads import (
        TestMixtureOfAttentionHeadsExpertKeyValue,
    )

    cfg = TestMixtureOfAttentionHeadsExpertKeyValue().preset()
    cfg.causal_attention_mask_flag = True
    cfg.experts_config.capacity_factor = 0.0
    sampler = cfg.experts_config.sampler_config
    if policy == "branch":
        router = sampler.router_config
        sampler.router_config = BranchRouterConfig(
            **{f.name: getattr(router, f.name) for f in fields(router)}
        )
    else:
        sampler.selection_config = (
            PriceSelectionConfig() if policy == "price" else SinkhornSelectionConfig()
        )
    with pytest.raises(ValueError, match="independent token"):
        cfg.build()


def test_price_replay_check_is_substitutable_and_preserves_pending_prices():
    class RejectingValidator(RoutingBatch.VALIDATOR):
        @staticmethod
        def validate_price_replay(pending):
            raise RuntimeError("replay check")

    class Replay(RoutingBatch):
        VALIDATOR = RejectingValidator

        @classmethod
        def recomputing(cls):
            return True

    prices = torch.ones(3)
    with pytest.raises(RuntimeError, match="replay check"):
        Replay.starting_prices(object(), prices)
    assert prices.tolist() == [1, 1, 1]
    pending = [prices, prices]
    with pytest.raises(RuntimeError, match="repeated price updates"):
        RoutingBatch.VALIDATOR.validate_price_replay(pending)
    assert len(pending) == 2
    assert RoutingBatch.VALIDATOR.validate_price_replay([prices]) is None
