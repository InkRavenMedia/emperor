"""Public Neuron Cluster routing checks for precision, token layout and trace storage."""

import math
from contextlib import ExitStack
from dataclasses import fields, replace

import pytest
import torch
from torch import nn

from emperor.halting import (
    AdaptiveComputationTimeConfig,
    ExitIdentity,
    HaltingHiddenStateModeOptions,
    RavenConfig,
    SoftHaltingConfig,
    SpikeCPConfig,
    TaskReadout,
)
from emperor.layers import AttentionResidualConfig
from emperor.linears import LinearLayerConfig
from emperor.neuron import (
    FixedRoundsExitConfig,
    NeuronClusterConfig,
    NeuronSequenceRoutingOptions,
)
from emperor.transformer import (
    SequenceExpansionConfig,
    TransformerDecoderLayerState,
    TransformerEncoderLayerState,
)
from unit.test_neuron import LearnableFourFieldSampler, NeuronTestCase, ScriptedSampler
from unit.test_neuron_local_routing import _local_tensor_config
from unit.test_transformer import encoder_stack


def _cluster(
    width=1, *, preserve=True, sequential=False, steps=1, history=False, **settings
):
    fixture = NeuronTestCase()
    encoder = encoder_stack(embedding_dim=4, num_layers=1)
    attention = encoder.layer_config.layer_model_config.attention_config
    attention.target_sequence_length = attention.source_sequence_length = 128
    neuron_config = fixture.full_sampler_neuron_config(model_config=encoder)
    if history:
        neuron_config = replace(
            neuron_config,
            sequence_residual_config=AttentionResidualConfig(
                residual_dim=4, block_size=1, rms_norm_epsilon=1e-06
            ),
        )
    config = NeuronClusterConfig(
        x_axis_total_neurons=2,
        y_axis_total_neurons=1,
        z_axis_total_neurons=1,
        max_steps=steps,
        beam_width=width,
        sequence_preserve_positions=preserve,
        sequence_routing_mode=(
            NeuronSequenceRoutingOptions.SEQUENTIAL
            if sequential
            else NeuronSequenceRoutingOptions.LEARNED
        ),
        neuron_config=neuron_config,
        **settings,
    )
    cluster = config.build().eval()
    for neuron in cluster.cluster.values():
        neuron.nucleus.model = nn.Identity()
        stay = neuron.terminal.neuron_connections.tolist().index([1, 1, 1])
        neuron.terminal.sampler = ScriptedSampler([stay], [1.0])
    return cluster


@pytest.mark.parametrize("width", [1, 2])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float64])
def test_masked_summary_preserves_dtype_precision_and_gradients(width, dtype):
    cluster = _cluster(width).to(dtype)
    observed = []
    router = cluster.entry_sampler.router.model
    with torch.no_grad():
        router.layers[0].model.weight_params.zero_()
        router.layers[0].model.bias_params.copy_(torch.tensor([0.0, -1000.0]))
    router.register_forward_pre_hook(lambda _, args: observed.append(args[0].hidden))
    value = 512.0 if dtype != torch.float64 else 1.0 + 1e-10
    hidden = torch.full((3, 128, 4), value, dtype=dtype)
    padding = torch.zeros(3, 128, dtype=torch.bool)
    padding[1, 1::2] = True
    padding[2] = True
    hidden[padding] = torch.inf
    hidden.requires_grad_()
    result = cluster(TransformerEncoderLayerState(hidden, key_padding_mask=padding))
    expected = hidden.masked_fill(padding.unsqueeze(-1), 0)
    torch.testing.assert_close(observed[0], expected[:, 0], rtol=0, atol=1e-13)
    torch.testing.assert_close(result.hidden, expected)
    torch.testing.assert_close(result.key_padding_mask, padding)
    # Keep the independent path-weight derivative representable in half precision.
    result.hidden.mean(dim=1).sum().backward()
    valid = (~padding).unsqueeze(-1).expand_as(hidden)
    torch.testing.assert_close(hidden.grad, valid.to(dtype) / hidden.size(1))


@pytest.mark.parametrize("width", [1, 2])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.bfloat16])
def test_extreme_masked_summary_retains_finite_means_and_gradients(width, dtype):
    cluster = _cluster(width).to(dtype)
    observed = []
    router = cluster.entry_sampler.router.model
    with torch.no_grad():
        router.layers[0].model.weight_params.zero_()
        router.layers[0].model.bias_params.copy_(torch.tensor([0.0, -1000.0]))
    router.register_forward_pre_hook(
        lambda module, args: observed.append(args[0].hidden)
    )
    high = torch.finfo(dtype).max
    low = torch.finfo(dtype).tiny * torch.finfo(dtype).eps
    padding = torch.ones(3, 128, dtype=torch.bool)
    padding[0, ::64] = False
    padding[1, :4] = False
    hidden = torch.full((3, 128, 4), torch.nan, dtype=dtype)
    hidden[0, ::64] = torch.tensor([high, -high, low, 3.0], dtype=dtype)
    hidden[1, :4] = torch.tensor([high, high, -high, -high], dtype=dtype)[:, None]
    hidden.requires_grad_()
    cluster(TransformerEncoderLayerState(hidden, key_padding_mask=padding))
    expected = hidden.new_zeros(3, 4)
    expected[0] = hidden[0, 0].detach()
    torch.testing.assert_close(observed[0], expected, rtol=0, atol=0)
    # A fallback that scales the incoming gradient before dividing it can
    # overflow even when it recovers the correct forward result.
    seed = torch.full_like(expected, high * 0.625)
    (gradient,) = torch.autograd.grad(observed[0], hidden, seed)
    counts = (~padding).sum(1, keepdim=True).clamp_min(1)
    target = (
        (seed / counts)[:, None].expand_as(hidden).masked_fill(padding[..., None], 0)
    )
    torch.testing.assert_close(gradient, target, rtol=0, atol=0)


@pytest.mark.parametrize("width", [1, 2])
@pytest.mark.parametrize("batch_size", [0, 1])
@pytest.mark.parametrize(
    "name,shape,dtype,error",
    [
        ("key_padding_mask", (1,), torch.bool, ValueError),
        ("key_padding_mask", (3,), torch.int64, TypeError),
        ("attention_mask", (2, 3), torch.bool, ValueError),
        ("attention_mask", (3, 3), torch.int32, TypeError),
    ],
)
def test_invalid_masks_reject_before_sampling(
    width, batch_size, name, shape, dtype, error
):
    cluster = _cluster(width, preserve=False)
    calls = []
    cluster.entry_sampler.router.model.register_forward_pre_hook(
        lambda *_: calls.append(1)
    )
    state = TransformerEncoderLayerState(
        torch.randn(batch_size, 3, 4),
        **{name: torch.zeros(batch_size, *shape, dtype=dtype)},
    )
    with pytest.raises(error, match=name):
        cluster(state)
    assert not calls


@pytest.mark.parametrize("width", [1, 2])
@pytest.mark.parametrize("soft", [False, True])
def test_finite_additive_key_bias_and_per_head_masks_follow_rows(width, soft):
    cluster = _cluster(width, halting_config=_soft_halting() if soft else None)
    cluster.entry_sampler = ScriptedSampler([1, 0], [0.75, 0.25])
    bias = torch.tensor([[0.0, -0.125, -torch.inf], [0.25, -torch.inf, 0.0]])
    attention = torch.arange(36.0).reshape(4, 3, 3)
    received = []
    for neuron in cluster.cluster.values():
        neuron.nucleus.register_forward_pre_hook(
            lambda _, args: received.append(args[0])
        )
    hidden = torch.randn(2, 3, 4, requires_grad=True)
    state = TransformerEncoderLayerState(
        hidden, key_padding_mask=bias, attention_mask=attention
    )
    result = cluster(state)
    for incoming in received[:2]:
        torch.testing.assert_close(incoming.key_padding_mask, bias)
        torch.testing.assert_close(incoming.attention_mask, attention)
    torch.testing.assert_close(result.key_padding_mask, bias)
    torch.testing.assert_close(result.attention_mask, attention)
    result.hidden.sum().backward()
    torch.testing.assert_close(
        hidden.grad, bias.isfinite().unsqueeze(-1).expand_as(hidden).float()
    )


@pytest.mark.parametrize("width", [1, 2])
def test_negative_infinity_and_boolean_exclusions_agree(width):
    cluster = _cluster(width, preserve=False)
    hidden = torch.arange(24.0).reshape(2, 3, 4)
    padding = torch.tensor([[False, True, False], [True, False, False]])
    boolean = TransformerEncoderLayerState(hidden, key_padding_mask=padding)
    additive = replace(
        boolean,
        key_padding_mask=torch.zeros_like(padding, dtype=hidden.dtype).masked_fill(
            padding, -torch.inf
        ),
    )
    first, second = cluster(boolean), cluster(additive)
    torch.testing.assert_close(first.hidden, second.hidden)
    torch.testing.assert_close(first.key_padding_mask, second.key_padding_mask)


@pytest.mark.parametrize(
    "dtype,autocast_dtype",
    [(torch.float16, torch.bfloat16), (torch.bfloat16, torch.float16)],
)
def test_beams_reject_incompatible_autocast_before_terminal_calls(
    dtype, autocast_dtype
):
    cluster = _cluster(2).to(dtype)
    cluster.entry_sampler = LearnableFourFieldSampler([0, 1], [0.75, 0.25]).to(dtype)
    hidden = torch.ones(3, 3, 4, dtype=dtype, requires_grad=True)
    visits = []
    with ExitStack() as stack:
        for neuron in cluster.cluster.values():
            for child in (neuron.nucleus, neuron.terminal):
                stack.enter_context(
                    child.register_forward_pre_hook(
                        lambda module, _: visits.append(module)
                    )
                )
        with (
            torch.autocast("cpu", dtype=autocast_dtype),
            pytest.raises(RuntimeError, match="autocast"),
        ):
            cluster(TransformerEncoderLayerState(hidden))
    assert visits == [neuron.nucleus for neuron in cluster.cluster.values()]


class _ShiftRows(nn.Module):
    def __init__(self, shift, dtype):
        super().__init__()
        self.shift = nn.Parameter(torch.tensor(shift, dtype=dtype))

    def forward(self, state):
        # A same-dtype child can update its private input and return an alias.
        hidden = state.hidden.to(self.shift.dtype)
        return replace(state, hidden=hidden.add_(self.shift))


@pytest.mark.parametrize("width", [1, 2])
def test_repeated_receivers_keep_private_rows_promotion_and_gradients(width):
    cluster = _cluster(width)
    cluster.entry_sampler = LearnableFourFieldSampler([0, 0, 1], [0.5, 0.375, 0.125])
    first, second = cluster.cluster.values()
    first.nucleus.model = _ShiftRows(1.0, torch.float32)
    second.nucleus.model = _ShiftRows(3.0, torch.float64)
    escape = first.terminal.neuron_connections.tolist().index([0, 1, 1])
    first.terminal.sampler = ScriptedSampler([escape], [1.0])
    source = torch.arange(24.0).reshape(2, 4, 3).transpose(1, 2)
    hidden = source.clone().requires_grad_()
    padding = torch.tensor([[False, True], [True, False], [False, False]]).T
    state = TransformerEncoderLayerState(hidden, key_padding_mask=padding.clone())
    visits = []

    def observe(module, args):
        visits.append((module, args[0].hidden.detach().clone()))

    with ExitStack() as stack:
        for neuron in (first, second):
            stack.enter_context(neuron.nucleus.register_forward_pre_hook(observe))
        result = cluster(state)
    assert [module for module, _ in visits] == [first.nucleus, second.nucleus]
    valid = hidden.masked_fill(padding.unsqueeze(-1), 0)
    torch.testing.assert_close(visits[0][1], valid.repeat_interleave(2, dim=0))
    torch.testing.assert_close(visits[1][1], valid)
    torch.testing.assert_close(hidden, source)
    torch.testing.assert_close(state.key_padding_mask, padding)
    torch.testing.assert_close(result.key_padding_mask, padding)

    # The beam discards the higher precision receiver. It still participates
    # in dtype promotion and must receive zero gradients on that path.
    weights = cluster.entry_sampler.probabilities
    left, right = first.nucleus.model.shift, second.nucleus.model.shift
    expected = ((valid + left) * (weights[0] + weights[1])).double()
    expected = expected + (valid.double() + right) * weights[2] * (width == 1)
    expected = expected.masked_fill(padding.unsqueeze(-1), 0)
    torch.testing.assert_close(result.hidden, expected)
    inputs = (hidden, weights, left, right)
    actual = torch.autograd.grad(
        result.hidden.square().sum(), inputs, create_graph=True
    )
    reference = torch.autograd.grad(expected.square().sum(), inputs, create_graph=True)
    torch.testing.assert_close(actual, reference)
    torch.testing.assert_close(
        torch.autograd.grad(actual[0].sum(), inputs),
        torch.autograd.grad(reference[0].sum(), inputs),
    )


def _route_mixed_escape(cluster):
    cluster.entry_sampler = ScriptedSampler([0], [1.0])
    sender, receiver = cluster.cluster.values()
    targets = sender.terminal.neuron_connections.tolist()
    sender.terminal.sampler = ScriptedSampler(
        [targets.index([0, 1, 1]), targets.index([2, 1, 1])], [0.75, 0.25]
    )
    # Both samples reach the same receiver. Only the second wins that route.
    sender.terminal.sampler.probabilities = torch.tensor([[0.75, 0.25], [0.25, 0.75]])
    return receiver


@pytest.mark.parametrize("local", [False, True])
def test_prediction_stopping_skips_escaped_winners_but_keeps_their_outputs(local):
    cluster = _cluster(
        steps=2,
        stopping_config=RavenConfig(kl_threshold=10, min_steps=2),
        learning_config=_local_tensor_config().learning_config if local else None,
    )
    receiver = _route_mixed_escape(cluster)
    receiver.nucleus.model = _ShiftRows(4.0, torch.float32)
    padding = torch.tensor([[False, True, False], [False, False, True]])
    hidden = torch.arange(24.0).reshape(2, 3, 4)
    inputs = hidden.masked_fill(padding[..., None], torch.inf).requires_grad_()
    probes = []

    def readout(values, mask):
        assert not values.requires_grad
        probes.append((values, mask))
        return values[:, 0, :2]

    with TaskReadout.bind(readout):
        result, trace = cluster(
            TransformerEncoderLayerState(inputs, key_padding_mask=padding),
            return_trace=True,
        )
    weights = torch.tensor([0.25, 0.75])[:, None, None]
    expected = hidden * weights + 4 if local else hidden + 4 * weights
    expected = expected.masked_fill(padding[..., None], 0)
    torch.testing.assert_close(result.hidden, expected)
    torch.testing.assert_close(result.key_padding_mask, padding)
    entry = hidden.masked_fill(padding[..., None], 0)
    torch.testing.assert_close(probes, [(entry, padding), (expected[1:], padding[1:])])
    (step,) = trace.steps
    assert step.chosen_branch_indices.tolist() == [0, 1]
    assert step.halt_mask.tolist() == [False, True]
    assert not step.active_mask.any()
    if local:
        assert step.exit_branch_indices.tolist() == [1, 1]
        assert trace.exit_rounds.tolist() == [2, 2]
    result.hidden.sum().backward()
    assert receiver.nucleus.model.shift.grad.item() == (16 if local else 8)


@pytest.mark.parametrize("local", [False, True])
@pytest.mark.parametrize("tensor", [False, True])
def test_calibrated_exit_requires_an_occupied_winner_at_the_cap(local, tensor):
    config = _local_tensor_config()
    learning = config.learning_config if local else None
    if tensor:
        cluster = replace(config, learning_config=learning).build()
        inputs = torch.ones(2, 4)
    else:
        cluster = _cluster(learning_config=learning)
        inputs = TransformerEncoderLayerState(torch.ones(2, 3, 4))
    _route_mixed_escape(cluster)
    identity = ExitIdentity.capture(cluster.eval(), ("a", "b"), "test", cap=2)
    calibration = SpikeCPConfig(target=0.9, max_size=2, interval=2).calibrate(
        identity, ("reference",), torch.zeros(1, 2, 2), torch.tensor([0])
    )

    def readout(values, mask):
        pytest.fail("An incomplete trajectory reached the calibration readout.")

    with (
        pytest.raises(ValueError, match="complete non-escaping"),
        calibration.bind(cluster, identity, ("escaped", "occupied")),
        TaskReadout.bind(readout),
    ):
        cluster(inputs)


def test_local_stopping_skips_an_unnecessary_probe_at_the_cap():
    cluster = _cluster(
        steps=1,
        stopping_config=RavenConfig(kl_threshold=0.1, min_steps=2),
        learning_config=_local_tensor_config().learning_config,
    )
    cluster.entry_sampler = ScriptedSampler([0], [1.0])
    inputs = torch.randn(2, 3, 4)
    probes = []

    def readout(values, mask):
        probes.append(values)
        return values[:, 0, :2]

    with TaskReadout.bind(readout):
        result, trace = cluster(TransformerEncoderLayerState(inputs), return_trace=True)
    torch.testing.assert_close(probes, [inputs])
    torch.testing.assert_close(result.hidden, inputs)
    assert trace.exit_rounds.tolist() == [2, 2]


def _act(mode, minimum):
    return AdaptiveComputationTimeConfig(
        threshold=0.99,
        min_steps=minimum,
        ponder_cost_weight=0.0,
        hidden_state_mode=mode,
        halting_gate_config=NeuronTestCase().router_config(4, 1).model_config,
    )


@pytest.mark.parametrize("width", [1, 2])
@pytest.mark.parametrize("minimum", [2, 3])
@pytest.mark.parametrize("act", [False, True])
def test_accumulated_encoder_distinguishes_dormant_and_zero_mass_steps(
    width, minimum, act
):
    mode = HaltingHiddenStateModeOptions.ACCUMULATED
    policy = (
        _act(mode, minimum=minimum)
        if act
        else replace(
            NeuronTestCase().halting_config(),
            min_steps=minimum,
            hidden_state_mode=mode,
        )
    )
    cluster = _cluster(width, steps=minimum, halting_config=policy if act else None)
    if not act:
        # Match the tensor route's live gate replacement. Only ACT declares
        # a forced final step at cluster configuration time.
        cluster.halting_model = policy.build().eval()
    cluster.entry_sampler = ScriptedSampler([0], [1.0])
    gate = cluster.halting_model.halting_gate_model.layers[0].model
    with torch.no_grad():
        for parameter in gate.parameters():
            parameter.zero_()
        gate.weight_params[0, -1] = -1000
    hidden = torch.ones(2, 2, 4)
    hidden[1, :, 0] = 0
    padding = torch.tensor([[False, True], [False, False]])
    hidden[padding] = torch.inf
    hidden.requires_grad_()
    result = cluster(TransformerEncoderLayerState(hidden, key_padding_mask=padding))

    # Dormant visits pass raw values. The first eligible gate spends 0 or
    # 1/2. The last visit spends the remainder on that accumulated input.
    expected = hidden.detach().masked_fill(padding[..., None], 0)
    expected[0] = 0
    expected[1] *= 0.75
    torch.testing.assert_close(result.hidden, expected)
    torch.testing.assert_close(result.key_padding_mask, padding)
    result.hidden[..., 1].sum().backward()
    torch.testing.assert_close(hidden.grad[..., 1], expected[..., 1])


@pytest.mark.parametrize("conversion", ["direct", "wrapper", "assign", "buffer"])
def test_winner_act_built_after_conversion_runs_in_the_neurons_mode_and_dtype(
    conversion,
):
    config = NeuronTestCase().neuron_config()
    neuron = config.build().eval()
    if conversion == "direct":
        neuron.double()
    elif conversion == "assign":
        neuron.load_state_dict(config.build().double().state_dict(), assign=True)
    else:
        if conversion == "buffer":
            neuron.nucleus.model = nn.Identity()
            neuron.terminal.sampler = ScriptedSampler([0], [1.0])
            assert not list(neuron.parameters())
        nn.ModuleList([neuron]).double()
    policy = _act(HaltingHiddenStateModeOptions.RAW, minimum=1)
    neuron.initialize_route_halting(policy, width=4)
    gate = neuron.route_halting_model
    assert not gate.training
    assert not gate.tracks_own_trajectory
    logits = gate.score(torch.randn(5, 4, dtype=torch.float64))
    assert logits.dtype == torch.float64 and logits.shape == (5,)


@pytest.mark.parametrize("act", [False, True])
def test_encoder_accepts_custom_gate_with_only_cumulative_probabilities(
    act, monkeypatch
):
    policy = (
        _act(HaltingHiddenStateModeOptions.RAW, minimum=1)
        if act
        else NeuronTestCase().halting_config()
    )
    cluster = _cluster(steps=2, halting_config=policy)
    cluster.entry_sampler = ScriptedSampler([0], [1.0])
    receiver = next(iter(cluster.cluster.values()))
    receiver.nucleus.model = _ShiftRows(2.0, torch.float32)
    gate = cluster.halting_model
    with torch.no_grad():
        for parameter in gate.parameters():
            parameter.zero_()
    update = gate.update_halting_state

    def cumulative_state(*args, **kwargs):
        state, output = update(*args, **kwargs)
        # A custom gate can construct its result from the public fields alone.
        return replace(state), output

    monkeypatch.setattr(gate, "update_halting_state", cumulative_state)
    hidden = torch.randn(3, 2, 4, requires_grad=True)
    result = cluster(TransformerEncoderLayerState(hidden))
    # ACT spends 1/2 twice. Stick breaking spends 1/2, 1/4 and the remainder.
    torch.testing.assert_close(result.hidden, hidden + (3.0 if act else 3.5))
    result.hidden.sum().backward()
    torch.testing.assert_close(hidden.grad, torch.ones_like(hidden))


@pytest.mark.parametrize("act", [False, True])
def test_small_halting_mass_still_weights_a_large_intermediate_response(act):
    policy = (
        _act(HaltingHiddenStateModeOptions.RAW, minimum=1)
        if act
        else NeuronTestCase().halting_config()
    )
    cluster = _cluster(steps=2, halting_config=policy)
    cluster.entry_sampler = ScriptedSampler([0], [1.0])
    first, second = cluster.cluster.values()
    other = first.terminal.neuron_connections.tolist().index([2, 1, 1])
    first.terminal.sampler = ScriptedSampler([other], [1.0])
    first.nucleus.model = _ShiftRows(-1e9, torch.float32)
    second.nucleus.model = _ShiftRows(1e9, torch.float32)
    gate = cluster.halting_model.halting_gate_model.layers[0].model
    with torch.no_grad():
        for parameter in gate.parameters():
            parameter.zero_()
        gate.weight_params[0, -1] = -2e-8

    # Responses 0, 1e9, 0 isolate the second step. Its mass is too small
    # to change the cumulative FP32 probability of 1/2 from the first step.
    result = cluster(TransformerEncoderLayerState(torch.full((1, 2, 4), 1e9)))
    probability = torch.tensor(-20.0).sigmoid().item()
    expected = 1e9 * probability * (1 if act else 0.5)
    value = result.hidden[0, 0, 0]
    assert value.item() == pytest.approx(expected)
    value.square().backward()
    derivative = 2 * expected**2 * (1 - probability) * 1e9
    assert gate.weight_params.grad[0, -1].item() == pytest.approx(derivative, rel=1e-5)


class _WideGate(nn.Module):
    def __init__(self, magnitude):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(-110.0, dtype=torch.float64))
        self.magnitude = magnitude

    def forward_hidden(self, hidden):
        halt = hidden[:, 0].double() / self.magnitude * self.weight
        return torch.stack((torch.zeros_like(halt), halt), dim=-1)


@pytest.mark.parametrize("width", [1, 2])
@pytest.mark.parametrize("custom", [False, True])
def test_stick_encoder_multiplies_tiny_mass_before_narrowing(width, custom):
    dtype = torch.float32 if custom else torch.bfloat16
    cluster = _cluster(
        width, steps=2, halting_config=NeuronTestCase().halting_config()
    ).to(dtype)
    cluster.entry_sampler = ScriptedSampler([0], [1.0])
    first, second = cluster.cluster.values()
    other = first.terminal.neuron_connections.tolist().index([2, 1, 1])
    first.terminal.sampler = ScriptedSampler([other], [1.0])
    magnitude = 2.0**100
    first.nucleus.model = _ShiftRows(-magnitude, dtype)
    second.nucleus.model = _ShiftRows(magnitude, dtype)
    if custom:
        gate = _WideGate(magnitude)
        cluster.halting_model.halting_gate_model = gate
        parameter = gate.weight
    else:
        parameter = next(cluster.halting_model.parameters())
        with torch.no_grad():
            parameter.zero_()
            parameter[0, 1] = -110 / magnitude
    hidden = torch.full((1, 2, 4), magnitude, dtype=dtype)

    result = cluster(TransformerEncoderLayerState(hidden))
    value = result.hidden[0, 0, 0]
    (derivative,) = torch.autograd.grad(value, parameter)
    expected = 0.5 * magnitude / (1 + math.exp(110))
    assert value.dtype == parameter.dtype
    if not custom:
        derivative = derivative[0, 1].double() / magnitude
    tolerance = 1e-12 if custom else torch.finfo(dtype).eps
    assert value.item() == pytest.approx(expected, rel=tolerance, abs=0)
    assert derivative.item() == pytest.approx(expected, rel=tolerance, abs=0)


@pytest.mark.parametrize("soft", [False, True])
@pytest.mark.parametrize(
    "dtype,amp", [(torch.float16, torch.bfloat16), (torch.bfloat16, torch.float16)]
)
def test_encoder_gate_preserves_promoted_dtypes_under_cross_autocast(soft, dtype, amp):
    policy = NeuronTestCase().halting_config()
    if soft:
        policy = SoftHaltingConfig(
            **{f.name: getattr(policy, f.name) for f in fields(policy)}
        )
    cluster = _cluster(steps=2, halting_config=policy).to(dtype).eval()
    cluster.entry_sampler = ScriptedSampler([0], [1.0])
    hidden = torch.ones(1, 1, 4, dtype=dtype, requires_grad=True)
    with torch.autocast("cpu", dtype=amp):
        result = cluster(TransformerEncoderLayerState(hidden))

    assert result.hidden.dtype == (dtype if soft else torch.float32)
    assert result.loss.dtype == torch.float32
    (gradient,) = torch.autograd.grad(result.hidden.sum() + result.loss, hidden)
    torch.testing.assert_close(gradient, torch.ones_like(hidden))


class _AffineResponse(nn.Module):
    def __init__(self, shift=0.0):
        super().__init__()
        self.shift = shift

    def forward(self, state):
        values = state.hidden - self.shift if self.shift else state.hidden * 0.5
        return replace(state, hidden=values)


@pytest.mark.parametrize("width", [1, 2])
@pytest.mark.parametrize("soft,shift", [(False, 0), (True, 0), (True, 4), (True, 4096)])
@pytest.mark.parametrize(
    "dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64]
)
def test_accumulated_encoder_ponder_preserves_token_gradients(
    width, soft, shift, dtype
):
    config = NeuronTestCase().halting_config(input_dim=4, threshold=0.995)
    config.hidden_state_mode = HaltingHiddenStateModeOptions.ACCUMULATED
    if soft:
        config = SoftHaltingConfig(
            **{f.name: getattr(config, f.name) for f in fields(config)}
        )
    cluster = _cluster(width, steps=6 if soft else 5, halting_config=config).double()
    cluster.entry_sampler = ScriptedSampler([0], [1.0])
    if soft:
        for site in cluster.cluster.values():
            site.nucleus.model = _AffineResponse(shift)
    gate = next(cluster.halting_model.parameters())
    with torch.no_grad():
        gate.zero_()
        gate[0, 1] = -3.0 if soft else -1.0
    values = [5.0] * 4 if soft else [3.75, 0.0, 0.0, 0.0]
    if shift:
        # A near-certain continuation can carry a large token value
        # even when every gate and token gradient fits its own dtype.
        values = [4.0 * shift] * 4
    reference = torch.tensor([[values]], dtype=torch.float64, requires_grad=True)
    unit = cluster(TransformerEncoderLayerState(reference))
    expected = torch.autograd.grad(unit.loss, (reference, gate))

    cluster.to(dtype)
    fraction = 0.215 if soft else 0.47
    weight = torch.finfo(dtype).max * (3 / 14 if shift else fraction)
    cluster.halting_model.ponder_cost_weight = weight
    source = reference.detach().to(dtype).requires_grad_()
    result = cluster(TransformerEncoderLayerState(source))
    gradients = torch.autograd.grad(
        result.loss, (source, next(cluster.halting_model.parameters()))
    )
    tolerance = max(4 * torch.finfo(dtype).eps, 1e-12)
    for actual, baseline in zip(
        (result.loss, *gradients), (unit.loss, *expected), strict=True
    ):
        torch.testing.assert_close(
            actual.double() / weight, baseline, atol=tolerance, rtol=tolerance
        )


@pytest.mark.parametrize("soft", [False, True])
@pytest.mark.parametrize(
    "dtype,exponent",
    [(torch.float32, -122), (torch.bfloat16, -114), (torch.float64, -1010)],
)
def test_ponder_weight_preserves_small_readout_gradients(soft, dtype, exponent):
    config = NeuronTestCase().halting_config(input_dim=4, threshold=0.995)
    config.hidden_state_mode = HaltingHiddenStateModeOptions.ACCUMULATED
    if soft:
        config = SoftHaltingConfig(
            **{f.name: getattr(config, f.name) for f in fields(config)}
        )
    cluster = _cluster(steps=4, halting_config=config).to(dtype)
    cluster.entry_sampler = ScriptedSampler([0], [1.0])
    for site in cluster.cluster.values():
        site.nucleus.model = _AffineResponse()
    gate = next(cluster.halting_model.parameters())
    with torch.no_grad():
        gate.zero_()
    gradients = []
    for weight in (1.0, torch.finfo(dtype).max / 8):
        cluster.halting_model.ponder_cost_weight = weight
        source = torch.tensor([[[2.0**exponent, 1.0, 0.0, 0.0]]], dtype=dtype)
        result = cluster(TransformerEncoderLayerState(source))
        (gradient,) = torch.autograd.grad(result.hidden[..., 0].sum(), gate)
        gradients.append(gradient[1, 0])
    assert gradients[0] != 0
    torch.testing.assert_close(gradients[1], gradients[0], atol=0, rtol=0.05)


class _ExpandingProcessor(nn.Module):
    def __init__(self, count):
        super().__init__()
        self.expansion = SequenceExpansionConfig(
            embedding_dim=4,
            max_new_tokens=count,
            model_config=LinearLayerConfig(bias_flag=True),
        ).build()
        with torch.no_grad():
            predictor = self.expansion.count_predictor
            predictor.weight_params.zero_()
            predictor.bias_params.zero_()
            predictor.bias_params[-1] = 2.0

    def forward(self, state):
        result = self.expansion(state.hidden, state.key_padding_mask)
        state.apply_expansion(result)
        return state


@pytest.mark.parametrize("width", [1, 2])
@pytest.mark.parametrize("holes", [True, False])
def test_expansion_keeps_original_slots_and_appends_every_new_token(width, holes):
    cluster = _cluster(width)
    cluster.entry_sampler = ScriptedSampler([0, 1], [0.75, 0.25])
    first, second = cluster.cluster.values()
    first.nucleus.model = _ExpandingProcessor(2)
    second.nucleus.model = _ExpandingProcessor(1)
    original = torch.arange(1.0, 17.0).reshape(1, 4, 4).requires_grad_()
    padding = torch.tensor([[False, holes, False, False]])
    state = TransformerEncoderLayerState(original, key_padding_mask=padding)
    result = cluster(state)
    assert result.hidden.shape == (1, 8, 4)
    expected = original.masked_fill(padding.unsqueeze(-1), 0)
    torch.testing.assert_close(result.hidden[:, :4], expected)
    if holes:
        torch.testing.assert_close(
            result.key_padding_mask, torch.tensor([[False, True] + [False] * 6])
        )
    else:
        assert result.key_padding_mask is None
    result.hidden[:, 4:].sum().backward()
    assert original.grad[padding].count_nonzero() == 0
    for neuron in (first, second):
        assert neuron.nucleus.model.expansion.new_position_vector.grad.abs().sum() > 0


def _soft_halting(mode=HaltingHiddenStateModeOptions.RAW, *, threshold=0.4):
    return SoftHaltingConfig(
        input_dim=4,
        threshold=threshold,
        min_steps=1,
        ponder_cost_weight=0.01,
        hidden_state_mode=mode,
    )


@pytest.mark.parametrize("soft", [False, True])
@pytest.mark.parametrize(
    "dtype,steps,gap", [(torch.bfloat16, 64, 6), (torch.float16, 200, 8)]
)
@torch.no_grad()
def test_small_halt_probabilities_conserve_encoder_mass(soft, dtype, steps, gap):
    policy = NeuronTestCase().halting_config()
    if soft:
        policy = SoftHaltingConfig(
            **{f.name: getattr(policy, f.name) for f in fields(policy)}
        )
    cluster = (
        _cluster(steps=steps - int(not soft), halting_config=policy).to(dtype).eval()
    )
    cluster.entry_sampler = ScriptedSampler([0], [1.0])
    gate = next(cluster.halting_model.parameters())
    gate.zero_()
    gate[0, 1] = -gap
    hidden = torch.ones(1, 1, 4, dtype=dtype)

    result = cluster(TransformerEncoderLayerState(hidden))

    # Each gate sees the same hidden value. Expected capped depth is the sum
    # of the probabilities of surviving at least one, two, ... steps.
    continuation = 1 / (1 + math.exp(-gap))
    expected = sum(continuation**step for step in range(1, steps + 1))
    torch.testing.assert_close(result.loss, hidden.new_tensor(expected), rtol=0, atol=0)
    torch.testing.assert_close(result.hidden, hidden, rtol=0, atol=0)


@torch.no_grad()
def test_act_encoder_accumulates_small_steps_until_the_forced_stop():
    policy = _act(HaltingHiddenStateModeOptions.RAW, minimum=1)
    cluster = _cluster(steps=300, halting_config=policy).bfloat16().eval()
    cluster.entry_sampler = ScriptedSampler([0], [1.0])
    gate = cluster.halting_model
    for parameter in gate.parameters():
        parameter.zero_()
    next(gate.parameters())[0, 0] = -7
    hidden = torch.ones(1, 1, 4, dtype=torch.bfloat16)

    result = cluster(TransformerEncoderLayerState(hidden))
    state = None
    for step in range(301):
        state, _ = gate.update_halting_state(state, hidden, final_step=step == 300)
    direct, _ = gate.finalize_weighted_accumulation(state, hidden)

    torch.testing.assert_close(result.hidden, hidden, rtol=0, atol=0)
    torch.testing.assert_close(direct, hidden, rtol=0, atol=0)


@pytest.mark.parametrize("dtype,steps", [(torch.bfloat16, 300), (torch.float16, 2056)])
@torch.no_grad()
def test_soft_ponder_counts_every_optional_encoder_visit(dtype, steps):
    template = NeuronTestCase().halting_config()
    policy = SoftHaltingConfig(
        **{f.name: getattr(template, f.name) for f in fields(template)}
    )
    cluster = _cluster(steps=steps, halting_config=policy).to(dtype)
    cluster.entry_sampler = ScriptedSampler([0], [1.0])
    gate = next(cluster.halting_model.parameters())
    gate.zero_()
    gate[0, 1] = -1000
    hidden = torch.ones(1, 1, 4, dtype=dtype)

    visits = []
    receiver = next(iter(cluster.cluster.values())).nucleus
    with receiver.register_forward_pre_hook(lambda *_: visits.append(1)):
        result = cluster(TransformerEncoderLayerState(hidden))

    # The first visit is mandatory. The gate spends all its mass at the cap.
    assert len(visits) == steps + 1
    torch.testing.assert_close(result.hidden, hidden, atol=0, rtol=0)
    torch.testing.assert_close(result.loss, hidden.new_tensor(steps), atol=0, rtol=0)


@pytest.mark.parametrize("width", [1, 2])
@pytest.mark.parametrize("preserve", [True, False])
@pytest.mark.parametrize("mode", list(HaltingHiddenStateModeOptions))
def test_soft_halt_freezes_the_previous_expansion_and_its_layout(width, preserve, mode):
    cluster = _cluster(width, preserve=preserve, halting_config=_soft_halting(mode))
    cluster.entry_sampler = ScriptedSampler([0], [1.0])
    processor = _ExpandingProcessor(1)
    next(iter(cluster.cluster.values())).nucleus.model = processor
    with torch.no_grad():
        processor.expansion.new_position_vector.fill_(10)

    # Packed expansion can fill existing holes without increasing the width.
    padding = torch.tensor([[False, True, False, True]])
    hidden = torch.ones(1, 4, 4, requires_grad=True)
    result = cluster(TransformerEncoderLayerState(hidden, key_padding_mask=padding))
    if preserve:
        expected = [1, 0, 1, 0, 11, 0]
        excluded = [False, True, False, True, False, True]
    else:
        expected = [1, 1, 11, 0]
        excluded = [False, False, False, True]
    torch.testing.assert_close(result.key_padding_mask, torch.tensor([excluded]))
    values = hidden.new_tensor(expected)[None, :, None].expand(-1, -1, 4)
    torch.testing.assert_close(result.hidden, values)
    result.hidden.sum().backward()
    gradient = (~padding).unsqueeze(-1).expand_as(hidden) * 1.5
    torch.testing.assert_close(hidden.grad, gradient)
    torch.testing.assert_close(
        processor.expansion.new_position_vector.grad, torch.ones(4)
    )


@pytest.mark.parametrize("width", [1, 2])
@pytest.mark.parametrize("mode", list(HaltingHiddenStateModeOptions))
def test_soft_halt_keeps_row_specific_lengths_across_later_visits(width, mode):
    cluster = _cluster(
        width, steps=2, history=True, halting_config=_soft_halting(mode, threshold=0.6)
    )
    cluster.entry_sampler = ScriptedSampler([0], [1.0])
    processor = _ExpandingProcessor(1)
    next(iter(cluster.cluster.values())).nucleus.model = processor
    gate = nn.Linear(4, 2, bias=False)
    cluster.halting_model._gate = nn.Sequential(gate)
    with torch.no_grad():
        processor.expansion.new_position_vector.zero_()
        gate.weight.zero_()
        gate.weight[0, 0] = 4

    # The first row freezes immediately, the second on the next visit. The
    # third continues. Zero values in the second row are valid generated tokens.
    hidden = torch.tensor([-1.0, 0.0, 1.0]).view(3, 1, 1).expand(3, 3, 4)
    hidden.requires_grad_()
    result = cluster(TransformerEncoderLayerState(hidden))
    padding = torch.arange(6)[None, :] >= torch.tensor([[4], [5], [6]])
    torch.testing.assert_close(result.key_padding_mask, padding)
    assert not result.hidden[padding].count_nonzero()
    (result.hidden.sum() + result.loss).backward()
    assert hidden.grad.isfinite().all() and gate.weight.grad.isfinite().all()


def test_soft_halt_gathers_the_selected_beam_parent_layout():
    cluster = _cluster(2, halting_config=_soft_halting())
    cluster.entry_sampler = ScriptedSampler([0, 1], [0.8, 0.2])
    first, second = cluster.cluster.values()
    first.nucleus.model = _ExpandingProcessor(1)
    second.nucleus.model = _ExpandingProcessor(2)
    sites = first.terminal.neuron_connections.tolist()
    first.terminal.sampler = ScriptedSampler(
        [sites.index([1, 1, 1]), sites.index([2, 1, 1])], [0.6, 0.4]
    )
    # Both retained paths came from the shorter first visit. The other
    # parent's extra valid token must not appear in the merged output.
    result = cluster(TransformerEncoderLayerState(torch.ones(1, 3, 4)))
    torch.testing.assert_close(
        result.key_padding_mask, torch.tensor([[False] * 4 + [True] * 3])
    )
    torch.testing.assert_close(result.hidden[:, :3], torch.full((1, 3, 4), 0.8))


def test_soft_halt_preserves_escaped_beams_after_a_discarded_expansion():
    cluster = _cluster(2, halting_config=_soft_halting())
    cluster.entry_sampler = ScriptedSampler([0], [1.0])
    first = next(iter(cluster.cluster.values()))
    first.nucleus.model = _ExpandingProcessor(1)
    sites = first.terminal.neuron_connections.tolist()
    # Only the unselected receiver expands. Neither retained path advances
    # halting, so the readout still has the previous width.
    first.terminal.sampler = ScriptedSampler(
        [sites.index(site) for site in ([0, 1, 1], [1, 0, 1], [1, 1, 1])],
        [0.55, 0.35, 0.10],
    )
    result = cluster(TransformerEncoderLayerState(torch.ones(1, 3, 4)))
    torch.testing.assert_close(
        result.key_padding_mask, torch.tensor([[False] * 4 + [True]])
    )
    torch.testing.assert_close(result.hidden[:, :3], torch.full((1, 3, 4), 0.9))


@pytest.mark.parametrize("sequential", [False, True])
def test_trace_fields_are_independent_snapshots_even_before_backward(sequential):
    cluster = _cluster(sequential=sequential, steps=2)
    hidden = torch.randn(2, 3, 4, requires_grad=True)
    state = TransformerEncoderLayerState(hidden)
    expected, baseline = cluster(state, return_trace=True)
    expected_gradient = torch.autograd.grad(expected.hidden.sum(), hidden)[0]
    coordinates = cluster.entry_coordinates.clone()
    result, trace = cluster(state, return_trace=True)
    _mutate_independent_fields(trace)
    torch.testing.assert_close(cluster.entry_coordinates, coordinates)
    result.hidden.sum().backward()
    torch.testing.assert_close(hidden.grad, expected_gradient)
    again, subsequent = cluster(state, return_trace=True)
    torch.testing.assert_close(again.hidden, expected.hidden)
    for before, after in zip(
        (baseline, *baseline.steps), (subsequent, *subsequent.steps), strict=True
    ):
        for field in fields(before):
            value = getattr(before, field.name)
            if isinstance(value, torch.Tensor):
                torch.testing.assert_close(value, getattr(after, field.name))


def test_rejects_bad_hidden_and_attention_layouts():
    cluster = _cluster()
    with pytest.raises(ValueError, match="input_dim"):
        cluster(TransformerEncoderLayerState(torch.randn(2, 3, 5)))
    hidden = torch.randn(2, 3, 4)
    for mask in (
        torch.zeros(3, 3, 3),
        torch.full((3, 3), torch.nan),
        torch.full((3, 3), torch.inf),
    ):
        with pytest.raises(ValueError, match="attention_mask"):
            cluster(TransformerEncoderLayerState(hidden, attention_mask=mask))


def test_empty_beam_keeps_validated_input_and_loss():
    cluster = _cluster(2)
    state = TransformerEncoderLayerState(
        torch.empty(0, 3, 4),
        loss=torch.tensor(5.0),
        attention_mask=torch.empty(0, 3, 3),
    )
    assert cluster(state) is state


def test_decoder_requires_fixed_visits_and_preserves_input():
    state = TransformerDecoderLayerState(
        torch.randn(2, 3, 4),
        target_attention_mask=torch.ones(3, 3, dtype=torch.bool).triu(1),
    )
    with pytest.raises(ValueError, match="Decoder"):
        _cluster()(state)
    result = _cluster(sequential=True)(state)
    torch.testing.assert_close(result.hidden, state.hidden)
    torch.testing.assert_close(
        result.target_attention_mask, state.target_attention_mask
    )


class _Biased(nn.Module):
    def forward(self, state):
        bias = state.key_padding_mask
        change = bias.masked_fill(bias.isneginf(), 0)
        return replace(state, hidden=state.hidden + change.unsqueeze(-1))


@pytest.mark.parametrize("width", [1, 2])
def test_packed_additive_bias_and_its_gradient_follow_token_order(width):
    cluster = _cluster(width, preserve=False)
    cluster.entry_sampler = ScriptedSampler([0], [1.0])
    for neuron in cluster.cluster.values():
        neuron.nucleus.model = _Biased()
    bias = torch.tensor([[0.25, -torch.inf, -0.5]], requires_grad=True)
    state = TransformerEncoderLayerState(torch.zeros(1, 3, 4), key_padding_mask=bias)
    result = cluster(state)
    torch.testing.assert_close(result.key_padding_mask, bias[:, [0, 2, 1]])
    torch.testing.assert_close(
        result.hidden, torch.tensor([[[0.5], [-1.0], [0.0]]]).expand(1, 3, 4)
    )
    result.hidden.sum().backward()
    torch.testing.assert_close(bias.grad, torch.tensor([[8.0, 0.0, 8.0]]))


@pytest.mark.parametrize("width", [1, 2])
@pytest.mark.parametrize("soft", [True, False])
@pytest.mark.parametrize(
    "mode",
    [HaltingHiddenStateModeOptions.RAW, HaltingHiddenStateModeOptions.ACCUMULATED],
)
def test_sequence_history_halting_keeps_excluded_slots_out_of_gradients(
    width, soft, mode
):
    config = (
        SoftHaltingConfig(
            input_dim=4,
            threshold=0.999,
            min_steps=1,
            ponder_cost_weight=0.01,
            hidden_state_mode=mode,
        )
        if soft
        else replace(NeuronTestCase().halting_config(), hidden_state_mode=mode)
    )
    cluster = _cluster(width, steps=2, history=True, halting_config=config)
    cluster.entry_sampler = ScriptedSampler([0, 1], [0.75, 0.25])
    with torch.no_grad():
        for parameter in cluster.halting_model.parameters():
            parameter.zero_()
    padding = torch.tensor([[False, True, False], [True, True, True]])
    hidden = torch.arange(24.0).reshape(2, 3, 4).requires_grad_()
    result = cluster(TransformerEncoderLayerState(hidden, key_padding_mask=padding))
    assert result.loss.isfinite()
    assert result.hidden.isfinite().all()
    assert not result.hidden[padding].count_nonzero()
    (result.hidden.sum() + result.loss).backward()
    assert hidden.grad.isfinite().all()
    assert not hidden.grad[padding].count_nonzero()
    assert hidden.grad[~padding].abs().sum() > 0


def test_sequential_history_with_no_trace():
    cluster = _cluster(sequential=True, history=True)
    hidden = torch.randn(2, 3, 4, requires_grad=True)
    result = cluster(TransformerEncoderLayerState(hidden))
    torch.testing.assert_close(result.hidden, hidden)
    result.hidden.sum().backward()
    torch.testing.assert_close(hidden.grad, torch.ones_like(hidden))


@pytest.mark.parametrize(("width", "local"), [(1, False), (2, False), (1, True)])
def test_missing_departure_retains_last_valid_visit(width, local):
    learning = None
    if local:
        learning = _local_tensor_config(
            policy=FixedRoundsExitConfig(rounds=2)
        ).learning_config
    cluster = _cluster(width, learning_config=learning)
    cluster.entry_sampler = ScriptedSampler([0], [1.0])
    name = next(iter(cluster.cluster))

    def prune(*args):
        del cluster.cluster[name]

    cluster.cluster[name].register_forward_hook(prune)
    hidden = torch.randn(2, 3, 4)
    result = cluster(TransformerEncoderLayerState(hidden))
    torch.testing.assert_close(result.hidden, hidden)


def test_expansion_rejects_resizing_attention_mask():
    cluster = _cluster()
    cluster.entry_sampler = ScriptedSampler([0], [1.0])
    next(iter(cluster.cluster.values())).nucleus.model = _ExpandingProcessor(1)
    state = TransformerEncoderLayerState(
        torch.zeros(1, 3, 4), attention_mask=torch.zeros(3, 3)
    )
    with pytest.raises(ValueError, match="attention_mask"):
        cluster(state)


def test_sequence_warmup_uses_each_neurons_own_progress():
    cluster = _cluster(growth_threshold=100, growth_warmup_steps=2)
    cluster.entry_sampler = ScriptedSampler([0, 1], [0.5, 0.5])
    first, second = cluster.cluster.values()
    first.nucleus.model = _Biased()
    first.register_buffer("warmup_remaining_steps", torch.tensor(2))
    state = TransformerEncoderLayerState(
        torch.zeros(1, 3, 4), key_padding_mask=torch.ones(1, 3)
    )
    # Half of the first visit has a half-strength offset; the second visits neuron 1.
    result = cluster(state)
    torch.testing.assert_close(result.hidden, torch.full_like(result.hidden, 0.75))
    assert not hasattr(second, "warmup_remaining_steps")


def test_birth_parent_rejects_mismatched_child_width():
    cluster = _cluster(
        growth_threshold=100, growth_warmup_steps=2, growth_local_maturity_flag=True
    )
    cluster.entry_sampler = ScriptedSampler([0], [1.0])
    first = next(iter(cluster.cluster.values()))
    first.nucleus.model = _ExpandingProcessor(1)
    first.register_buffer("growth_parent_coordinate", torch.tensor([2, 1, 1]))
    with pytest.raises(ValueError, match="matching shapes"):
        cluster(TransformerEncoderLayerState(torch.zeros(1, 3, 4)))


def test_tensor_processing_rejects_a_malformed_layer_state(monkeypatch):
    cfg = NeuronTestCase().full_sampler_neuron_config()
    cluster = (
        NeuronClusterConfig(
            x_axis_total_neurons=1,
            y_axis_total_neurons=1,
            z_axis_total_neurons=1,
            max_steps=1,
            neuron_config=cfg,
        )
        .build()
        .eval()
    )
    neuron = next(iter(cluster.cluster.values()))
    monkeypatch.setattr(neuron, "process_signal_state", lambda hidden: hidden)
    with pytest.raises(TypeError, match="LayerState"):
        cluster(torch.zeros(1, 4))


def _mutate_independent_fields(trace):
    assert trace.steps
    pointers = set()
    for snapshot in (trace, *trace.steps):
        for field in fields(snapshot):
            value = getattr(snapshot, field.name)
            if isinstance(value, torch.Tensor):
                assert value.grad_fn is None
                assert value.data_ptr() not in pointers
                pointers.add(value.data_ptr())
                value.fill_(99)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_tensor_balance_is_finite_after_trace_mutation(dtype):
    cluster = (
        NeuronClusterConfig(
            x_axis_total_neurons=2,
            y_axis_total_neurons=1,
            z_axis_total_neurons=1,
            max_steps=2,
            routing_balance_loss_weight=0.1,
            neuron_config=NeuronTestCase().full_sampler_neuron_config(),
        )
        .build()
        .to(dtype)
        .eval()
    )
    coordinates = cluster.entry_coordinates.clone()
    hidden = torch.randn(4, 4, dtype=dtype, requires_grad=True)
    output, loss, trace = cluster(hidden, return_trace=True)
    _mutate_independent_fields(trace)
    torch.testing.assert_close(cluster.entry_coordinates, coordinates)
    assert loss.isfinite() and loss > 0
    (output.sum() + loss).backward()
    assert hidden.grad.isfinite().all()
    again, next_loss = cluster(hidden)
    torch.testing.assert_close(again, output)
    torch.testing.assert_close(next_loss, loss)
