"""Public Neuron Cluster routing checks for precision, token layout and trace storage."""

from dataclasses import fields, replace

import pytest
import torch
from torch import nn

from emperor.halting import HaltingHiddenStateModeOptions, SoftHaltingConfig
from emperor.layers import AttentionResidualConfig
from emperor.linears import LinearLayerConfig
from emperor.neuron import NeuronClusterConfig, NeuronSequenceRoutingOptions
from emperor.transformer import (
    SequenceExpansionConfig,
    TransformerDecoderLayerState,
    TransformerEncoderLayerState,
)
from unit.test_neuron import NeuronTestCase, ScriptedSampler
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
def test_finite_additive_key_bias_and_per_head_masks_follow_rows(width):
    cluster = _cluster(width)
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


@pytest.mark.parametrize("width", [1, 2])
def test_missing_departure_retains_last_valid_visit(width):
    cluster = _cluster(width)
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
