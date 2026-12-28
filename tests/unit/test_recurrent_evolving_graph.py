"""Independent graph compositions and exact attention factors for Graph Machine."""

import math
from copy import deepcopy
from dataclasses import replace

import pytest
import torch

from emperor._validation import RecurrentSlotLayout
from emperor.attention import AttentionLayerState
from emperor.layers import (
    EvolvingGraphLayerState,
    EvolvingGraphRecurrentConfig,
    LayerNormPositionOptions,
    LayerState,
    NormalizationOptions,
)
from emperor.linears import LinearLayerConfig
from support.hierarchical_embedding import adaptive_stack, moe_config
from support.layers import linear_stack_config
from support.recurrent import FailingStochasticStateBlockConfig, RecordingBlockConfig
from tests.unit.test_recurrent_composition_blocks import _encoder_block, _self_attention


def _config(width=1, steps=1, **options):
    return replace(
        EvolvingGraphRecurrentConfig(
            input_dim=width,
            output_dim=width,
            initial_iterations=steps,
            max_steps=steps,
            iteration_increment=1,
            forward_calls_before_iteration_increment=1,
            block_config=RecordingBlockConfig(),
            recurrent_layer_norm_position=LayerNormPositionOptions.DISABLED,
            recurrent_normalization=NormalizationOptions.RMS_NORM,
            edge_slots=1,
            edge_dim=1,
            address_epsilon=1e-20,
        ),
        **options,
    )


def _neutral(**options):
    model = _config(**options).build().double().eval()
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
        model.block_model.scale.fill_(1)
        model.step.message.node_value.model.weight_params.fill_(1)
    return model


def test_repeated_chain_uses_composed_addresses_and_persistent_edge_features():
    model = _neutral(steps=2)
    referral = model.step.referral
    with torch.no_grad():
        for role in (
            referral.first_value,
            referral.second_value,
            referral.intermediate_value,
            referral.output,
        ):
            role.model.weight_params.fill_(1)
    x = torch.tensor([[[1], [3], [7], [11]]], dtype=torch.double)
    features = x.new_tensor([[[2], [4], [6], [8]]])
    p = torch.eye(4, dtype=torch.double)[[1, 2, 3, 3]].unsqueeze(0)
    state = EvolvingGraphLayerState(
        x,
        initial_addresses=p.unsqueeze(2),
        initial_edge_features=features.unsqueeze(2),
    )
    before = deepcopy(state)
    history = []
    with model.step.register_forward_hook(lambda _, args, out: history.append(out)):
        result = model(state)
    assert result is state and len(history) == 2
    # At zero logits every temperature is one. One slot composes as P @ P.
    p2 = p @ p
    p4 = p2 @ p2
    x1 = x + p2 @ x
    x2 = x1 + p4 @ x1
    e1 = 2 * features + p @ (x + features)
    e2 = 2 * e1 + p2 @ (x1 + e1)
    for actual, expected_p, expected_x, expected_e in zip(
        history,
        [p2, p4],
        [x1, x2],
        [e1, e2],
        strict=True,
    ):
        torch.testing.assert_close(actual.addresses.squeeze(2), expected_p)
        torch.testing.assert_close(actual.hidden, expected_x)
        torch.testing.assert_close(actual.edge_features.squeeze(2), expected_e)
    assert history[0].hidden[0, 0].item() == pytest.approx(8.0)
    assert history[0].hidden[0, 0].item() != pytest.approx(4.0)
    torch.testing.assert_close(result.addresses, p4.unsqueeze(2))
    torch.testing.assert_close(result.edge_features, e2.unsqueeze(2))
    torch.testing.assert_close(result.initial_addresses, before.initial_addresses)
    torch.testing.assert_close(
        result.initial_edge_features, before.initial_edge_features
    )
    # Returned diagnostics are not initial conditions on the next call.
    result.addresses.zero_()
    result.edge_features.zero_()
    result.hidden = x
    torch.testing.assert_close(model(result).hidden, x2)


def test_nonzero_temperatures_sharpen_routes_and_message_weights():
    model = _neutral()
    # softplus(log(exp(2)-1)) = 2. The horizontal shift maps log(1+e) to two.
    with torch.no_grad():
        bias = math.log1p(math.e)
        model.step.referral.sharpen.temperature.model.bias_params.fill_(bias)
        model.step.message.factors.model.bias_params[0].fill_(bias)
    x = torch.tensor([[[2.0], [6.0]]], dtype=torch.double)
    p = x.new_tensor([[[0.75, 0.25], [0.25, 0.75]]])
    state = EvolvingGraphLayerState(x, initial_addresses=p.unsqueeze(2))
    result = model(state)
    # Squaring and normalizing each row yields [.9,.1] before two-hop referral.
    p2 = x.new_tensor([[[0.82, 0.18], [0.18, 0.82]]])
    message = p2.square() / (0.82**2 + 0.18**2)
    torch.testing.assert_close(result.addresses, p2.unsqueeze(2))
    torch.testing.assert_close(result.hidden, x + message @ x)


def test_referral_normalizes_intermediate_nodes_and_slots_jointly():
    model = _neutral(edge_slots=2)
    with torch.no_grad():
        model.step.referral.node_query.model.bias_params.fill_(1)
        model.step.referral.second_key.model.weight_params.fill_(1)
    x = torch.tensor([[[2.0], [6.0]]], dtype=torch.double)
    addresses = x.new_tensor([[[[1, 0], [0, 1]], [[0, 1], [0, 1]]]])
    edges = x.new_tensor([[[[math.log(3)], [0]], [[0], [0]]]], requires_grad=True)
    state = EvolvingGraphLayerState(
        x,
        initial_addresses=addresses,
        initial_edge_features=edges,
    )
    out = model(state)
    # First-hop masses 1/2,1/2 and second factors 3,1,1,1 give 3/6,1/6,1/6,1/6.
    # Only the first pair leads to node zero. Two separate softmaxes would give 3/8.
    torch.testing.assert_close(out.addresses[0, 0], x.new_full((2, 2), 0.5))
    assert out.hidden[0, 0].item() == pytest.approx(6.0)
    (derivative,) = torch.autograd.grad(out.hidden[0, 0, 0], edges)
    assert derivative[0, 0, 0, 0].item() == pytest.approx(-1.0)


def test_fractional_route_gradients_and_forbidden_destinations():
    model = _neutral(address_epsilon=1e-5)
    x = torch.tensor([[[0.0], [2.0], [6.0]]], dtype=torch.double)
    fraction = x.new_tensor(0.25, requires_grad=True)
    first = torch.stack((x.new_tensor(0), fraction, 1 - fraction))
    p = torch.stack((first, x.new_tensor([0, 1, 0]), x.new_tensor([0, 0, 1])))
    legal = torch.tensor(
        [[[False, True, True], [False, True, False], [False, False, True]]]
    )
    state = EvolvingGraphLayerState(
        x,
        initial_addresses=p[None, :, None],
        allowed_destinations=legal,
    )
    out = model(state)
    assert out.addresses.squeeze(2)[~legal].count_nonzero() == 0
    torch.testing.assert_close(
        out.addresses.sum(-1), torch.ones(1, 3, 1, dtype=x.dtype)
    )
    torch.testing.assert_close(out.addresses[0, 0, 0], first)
    assert out.hidden[0, 0].item() == pytest.approx(5.0)
    (derivative,) = torch.autograd.grad(out.hidden[0, 0, 0], fraction)
    assert derivative.item() == pytest.approx(-4.0)


@pytest.mark.parametrize("batch_first", [False, True])
def test_local_priors_and_padding_remain_within_the_example(batch_first):
    model = _neutral(edge_slots=3)
    x = torch.tensor([[[1], [2], [3], [999]], [[0], [1], [2], [3]]], dtype=torch.double)
    padding = torch.tensor([[False, False, False, True], [True, True, True, True]])
    hidden = (x if batch_first else x.transpose(0, 1)).requires_grad_()
    state = EvolvingGraphLayerState(hidden, key_padding_mask=padding)
    with RecurrentSlotLayout.bind(4, batch_first=batch_first):
        initial = model.step.initialize_recurrent_state(state)
        result = model(state)
    assert result.key_padding_mask is padding
    expected = torch.eye(4, dtype=x.dtype)[[1, 0, 2]]
    torch.testing.assert_close(initial.addresses[0, 1], expected)
    assert result.addresses[1].count_nonzero() == 0
    assert result.addresses[0, :, :, 3].count_nonzero() == 0
    assert result.edge_features[padding].count_nonzero() == 0
    torch.testing.assert_close(
        result.addresses[0, :3].sum(-1), torch.ones(3, 3, dtype=x.dtype)
    )
    first = result.hidden if batch_first else result.hidden.transpose(0, 1)
    torch.testing.assert_close(first[padding], x[padding])
    torch.testing.assert_close(first[0, :3], model(LayerState(x[:1, :3])).hidden[0])
    (derivative,) = torch.autograd.grad(first[0, :3].sum(), hidden)
    assert (derivative if batch_first else derivative.transpose(0, 1))[
        padding
    ].count_nonzero() == 0


@pytest.mark.parametrize("adaptive", [False, True])
@pytest.mark.parametrize("expert", [False, True])
def test_selectable_processing_and_role_gradients_with_strict_resume(adaptive, expert):
    if expert:
        block = moe_config(32, 32, adaptive=adaptive)
    else:
        block = adaptive_stack(32, 32) if adaptive else linear_stack_config(32)
    template = _config(
        width=32,
        steps=3,
        initial_iterations=2,
        block_config=block,
        edge_slots=2,
        edge_dim=4,
        referral_config=LinearLayerConfig(bias_flag=False),
        message_config=linear_stack_config(32),
        edge_model_config=linear_stack_config(4),
    )
    before = deepcopy(template)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(913)
        model = template.build().eval()
        x = torch.randn(2, 4, 32, requires_grad=True)
    assert template == before and model.requires_sequence_input
    calls = []
    with model.block_model.register_forward_hook(lambda *_: calls.append(1)):
        out = model(EvolvingGraphLayerState(x))
    assert out.hidden.shape == x.shape and len(calls) == 2
    assert model.step.referral.node_query.model.bias_params is None
    assert out.addresses.shape == (2, 4, 2, 4) and out.addresses.requires_grad
    assert out.edge_features.shape == (2, 4, 2, 4)
    out.hidden.square().mean().backward()
    assert x.grad.isfinite().all() and x.grad.abs().sum() > 0
    for module in (
        model.block_model,
        model.step.referral.second_key,
        model.step.message.node_value,
        model.step.referral.edge_model,
    ):
        assert any(
            p.grad is not None and p.grad.isfinite().all() and p.grad.abs().sum() > 0
            for p in module.parameters()
        )
    restored = template.build().eval()
    restored.load_state_dict(model.state_dict(), strict=True)
    assert restored.recurrent_iteration_schedule.active_iterations == 3
    with torch.inference_mode():
        torch.testing.assert_close(
            restored(LayerState(x)).hidden, model(LayerState(x)).hidden
        )


def test_gradient_boundary_detaches_addresses_and_edges_together_and_preserves_caller_loss():
    model = _config(
        width=3, edge_slots=2, edge_dim=2, steps=3, gradient_transition_count=1
    ).build()
    x = torch.randn(2, 4, 3, requires_grad=True)
    cost = torch.tensor(0.125, requires_grad=True)
    history = []
    with model.step.register_forward_hook(lambda _, args, out: history.append(out)):
        result = model(EvolvingGraphLayerState(x, loss=cost))
    assert [s.edge_features.requires_grad for s in history] == [False, False, True]
    assert [s.addresses.requires_grad for s in history] == [False, False, True]
    assert model.block_model.grad_modes == [False, False, True]
    torch.testing.assert_close(result.loss, cost + 0.75)
    assert torch.autograd.grad(result.loss, cost)[0].item() == 1
    result.hidden.sum().backward()
    assert x.grad is None


def test_mixed_precision_and_branched_depth_growth():
    model = (
        _config(
            width=4,
            edge_dim=2,
            edge_slots=2,
            steps=2,
            initial_iterations=1,
            smooth_iteration_growth_flag=True,
            gradient_transition_count=1,
            forward_calls_before_iteration_increment=4,
        )
        .build()
        .bfloat16()
        .eval()
    )
    model.recurrent_iteration_schedule.forward_call_progress.fill_(4)
    x = torch.randn(2, 3, 4, dtype=torch.bfloat16)
    out = model(EvolvingGraphLayerState(x))
    assert out.hidden.isfinite().all() and out.hidden.dtype == x.dtype
    assert out.addresses.dtype == torch.float32
    torch.testing.assert_close(out.addresses.sum(-1), torch.ones(2, 3, 2))
    out.hidden.float().sum().backward()
    assert any(
        p.grad is not None and p.grad.abs().sum() > 0
        for p in model.step.referral.parameters()
    )


def test_failed_transition_rolls_back_state_schedule_and_noise():
    model = _config(
        steps=3,
        initial_iterations=2,
        block_config=FailingStochasticStateBlockConfig(fail_on_transition_step=2),
    ).build()
    x = torch.randn(2, 3, 1)
    before_addresses = torch.ones(1)
    caller = EvolvingGraphLayerState(x, addresses=before_addresses)
    before = torch.get_rng_state()
    with pytest.raises(RuntimeError, match="target transition failed"):
        model(caller)
    assert caller.hidden is x and caller.addresses is before_addresses
    assert torch.equal(before, torch.get_rng_state())
    assert model.block_model.transition_step.item() == 0
    assert model.recurrent_iteration_schedule.active_iterations == 2
    model.block_model.cfg.fail_on_transition_step = None
    assert model(caller).hidden.isfinite().all()
    assert model.recurrent_iteration_schedule.active_iterations == 3


@pytest.mark.parametrize(
    "key,value",
    [
        ("edge_dim", 0),
        ("edge_slots", False),
        ("max_nodes", 0),
        ("max_referral_elements", 0),
        ("address_epsilon", float("nan")),
        ("address_epsilon", 0),
        ("address_epsilon", 2),
        ("referral_config", "bad"),
        ("message_config", 42),
        ("edge_model_config", object()),
    ],
)
def test_invalid_config_rejected_without_rng_draws(key, value):
    before = torch.get_rng_state()
    with pytest.raises((TypeError, ValueError), match=key):
        _config(**{key: value}).build()
    assert torch.equal(before, torch.get_rng_state())


def test_preallocation_limits_and_causal_contract():
    before = torch.get_rng_state()
    with pytest.raises(ValueError, match="max_referral_elements"):
        _config(edge_dim=10**9).build()
    assert torch.equal(before, torch.get_rng_state())
    model = _config(edge_slots=2, max_nodes=5, max_referral_elements=80).build()
    with pytest.raises(ValueError, match="max_nodes"):
        model(LayerState(torch.ones(1, 6, 1)))
    with pytest.raises(ValueError, match="max_referral_elements"):
        model(LayerState(torch.ones(2, 4, 1)))
    with pytest.raises(ValueError, match="rank|nodes"):
        model(LayerState(torch.ones(2, 1)))
    mask = torch.ones(3, 3, dtype=torch.bool).triu(1)
    with pytest.raises(ValueError, match="causal"):
        model(AttentionLayerState(torch.ones(1, 3, 1), attention_mask=mask))
    assert not model.block_model.calls
    attention = _self_attention(4, 3)
    attention.causal_attention_mask_flag = True
    with pytest.raises(ValueError, match="causal"):
        _config(width=4, block_config=_encoder_block(4, attention)).build()


@pytest.mark.parametrize(
    "settings,message",
    [
        ({"initial_addresses": torch.ones(1, 3, 1, 3)}, "sum|mass"),
        (
            {
                "initial_addresses": torch.tensor(
                    [[[[-1.0, 2.0, 0.0]], [[0.0, 1.0, 0.0]], [[0.0, 0.0, 1.0]]]]
                )
            },
            "nonnegative",
        ),
        ({"initial_edge_features": torch.ones(1, 3, 2, 1)}, "initial_edge_features"),
        (
            {"allowed_destinations": torch.zeros(1, 3, 3, dtype=torch.bool)},
            "allowed_destinations",
        ),
        ({"allowed_destinations": torch.eye(3)[None]}, "allowed_destinations"),
        (
            {
                "initial_addresses": torch.eye(3)[None, :, None],
                "allowed_destinations": ~torch.eye(3, dtype=torch.bool)[None],
            },
            "forbidden|illegal",
        ),
    ],
)
def test_bad_topology_is_rejected_before_block(settings, message):
    model = _config().build()
    with pytest.raises((ValueError, TypeError), match=message):
        model(EvolvingGraphLayerState(torch.ones(1, 3, 1), **settings))
    assert not model.block_model.calls
