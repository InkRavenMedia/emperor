"""CTM reference trajectories, private GLUs, statistics, and action causality."""

from dataclasses import replace
from math import log, sqrt

import pytest
import torch

from emperor.attention import AttentionLayerState
from emperor.layers import (
    LayerNormPositionOptions,
    LayerState,
    NormalizationOptions,
    SynchronyRecurrentConfig,
)
from emperor.linears import LinearLayerConfig
from support.hierarchical_embedding import adaptive_stack, moe_config
from support.layers import linear_stack_config
from support.recurrent import RecordingBlockConfig


def config(width=2, **changes):
    return replace(
        SynchronyRecurrentConfig(
            input_dim=width,
            output_dim=width,
            initial_iterations=3,
            max_steps=3,
            iteration_increment=1,
            forward_calls_before_iteration_increment=2,
            recurrent_layer_norm_position=LayerNormPositionOptions.DISABLED,
            recurrent_normalization=NormalizationOptions.RMS_NORM,
            history_length=2,
            action_neurons=1,
            output_neurons=1,
            block_config=RecordingBlockConfig(),
        ),
        **changes,
    )


def _identity(projection):
    torch.nn.init.eye_(projection.model.weight_params)
    projection.model.bias_params.zero_()


def _known_model():
    model = config().build().double().eval()
    step = model.step
    with torch.no_grad():
        step.initial_activation.copy_(torch.tensor([2.0, 3.0]))
        step.initial_history.copy_(torch.tensor([[1.0, 4.0], [2.0, 5.0]]))
        step.action.decay.fill_(log(2))
        step.answer.decay.fill_(log(2))
        for projection in (
            step.query,
            step.key,
            step.value,
            step.synapse_input,
            step.readout,
        ):
            _identity(projection)
        step.synapse_input.model.weight_params.zero_()
        step.synapse_input.model.weight_params[0, 0] = 1.0
        step.synapse_input.model.weight_params[3, 1] = 1.0
        step.neurons.first_weight.zero_()
        step.neurons.first_bias.zero_()
        step.neurons.first_weight[0, :, 0] = torch.tensor([2.0, 4.0])
        step.neurons.first_weight[1, 0, 0] = -1.0
    return model


def test_per_neuron_rolling_traces_and_old_action_new_answer():
    model = _known_model()
    x = torch.tensor([[1.0, 0.0]], dtype=torch.double)
    current = model.step.initialize_recurrent_state(LayerState(x))
    output = model.step(current, tracks_gradients=True)
    probability = torch.tensor(10.0 / sqrt(2), dtype=torch.double).sigmoid()
    # Action is old neuron 1 squared, projected onto coordinate zero.
    torch.testing.assert_close(output.action_stats.numerator, x.new_tensor([[9.0]]))
    torch.testing.assert_close(
        model.block_model.calls[0].hidden, x.new_tensor([[probability, 3.0]])
    )
    torch.testing.assert_close(
        output.history, x.new_tensor([[[4.0, probability], [5.0, 3.0]]])
    )
    activation = 4 + 2 * probability
    torch.testing.assert_close(output.activation, x.new_tensor([[activation, -2.5]]))
    # The answer includes the initial seed plus the newly evaluated private models.
    expected = (0.5 * 4 + activation.square()) / sqrt(1.5)
    torch.testing.assert_close(output.hidden, x.new_tensor([[expected, 0.0]]))
    follow = model.step(output, tracks_gradients=True)
    torch.testing.assert_close(follow.history[..., 0], output.history[..., 1])
    torch.testing.assert_close(follow.action_stats.numerator, x.new_tensor([[10.75]]))
    torch.testing.assert_close(follow.answer_stats.mass, x.new_tensor([[1.75]]))


def test_direct_discounted_product_sums_and_derivatives():
    model = config(action_neurons=2, output_neurons=2).build().double()
    action = model.step.action
    with torch.no_grad():
        action.decay.fill_(log(2.0))
    # First-last uses (0,0), (0,1), (1,1) in this width-two case.
    inputs = torch.tensor(
        [[1.0, 2.0], [3.0, 1.0], [2.0, -1.0]], dtype=torch.double, requires_grad=True
    )
    stats = None
    for tick in range(3):
        stats = action(inputs[tick : tick + 1], stats)
        expected = [2.0, 4.0 / sqrt(1.5), 0.0][tick]
        assert stats.normalized()[0, 1].item() == pytest.approx(expected)
    gradient, rate = torch.autograd.grad(
        stats.normalized()[0, 1], (inputs, action.decay)
    )
    torch.testing.assert_close(gradient[0], inputs.new_tensor([0.5, 0.25]) / sqrt(1.75))
    assert rate[1].item() == pytest.approx(-2.5 / sqrt(1.75))
    assert action.decay is not model.step.answer.decay
    assert "step.action.indices" in model.state_dict()


def test_action_changes_observation_even_for_one_site_and_answer_is_separate():
    model = _known_model()
    x = torch.tensor([[0.5, 0.0]], dtype=torch.double)
    first = model(LayerState(x)).hidden
    observation = model.block_model.calls[0].hidden.clone()
    with torch.no_grad():
        model.step.action.indices.zero_()
    changed = model(LayerState(x)).hidden
    assert not torch.allclose(observation, model.block_model.calls[3].hidden)
    assert not torch.allclose(first, changed)
    with torch.no_grad():
        model.step.readout.model.weight_params.zero_()
    assert model(LayerState(x)).hidden.count_nonzero() == 0
    torch.testing.assert_close(
        model.block_model.calls[6].hidden, model.block_model.calls[3].hidden
    )


@pytest.mark.parametrize(
    "expert,adaptive", [(False, False), (False, True), (True, False), (True, True)]
)
def test_processor_selection_gradients_and_resume(expert, adaptive):
    torch.manual_seed(197)
    block = (
        moe_config(32, 32, adaptive=adaptive)
        if expert
        else (
            adaptive_stack(32, 32)
            if adaptive
            else linear_stack_config(32, bias_flag=True)
        )
    )
    template = config(
        32,
        block_config=block,
        action_neurons=4,
        output_neurons=4,
        history_length=3,
        neuron_hidden_dim=4,
        query_config=LinearLayerConfig(bias_flag=False),
    )
    model = template.build().eval()
    inputs = torch.randn(2, 4, 32, requires_grad=True)
    calls = []
    with model.block_model.register_forward_hook(lambda *_: calls.append(1)):
        answer = model(LayerState(inputs)).hidden
    assert answer.shape == inputs.shape and len(calls) == 3
    answer.sum().backward()
    for module in (
        model.step.query,
        model.step.neurons,
        model.step.readout,
        model.block_model,
        model.step.action,
        model.step.answer,
    ):
        assert any(
            p.grad is not None and p.grad.isfinite().all() and p.grad.abs().sum() > 0
            for p in module.parameters()
        )
    assert model.step.query.model.bias_params is None
    restored = template.build().eval()
    restored.load_state_dict(model.state_dict(), strict=True)
    torch.testing.assert_close(restored(LayerState(inputs)).hidden, answer)


def test_padding_and_examples_are_isolated_and_empty_banks_finite():
    model = _known_model()
    x = torch.tensor(
        [
            [[1.0, 0.0], [2.0, -1.0], [123.0, 456.0]],
            [[7.0, -8.0], [2.0, 4.0], [3.0, 1.0]],
        ],
        dtype=torch.double,
    )
    mask = torch.tensor([[False, False, True], [True, True, True]])
    out = model(AttentionLayerState(hidden=x, key_padding_mask=mask))
    assert out.key_padding_mask is mask and torch.isfinite(out.hidden).all()
    assert out.hidden[mask].count_nonzero() == 0
    short = model(LayerState(x[:1, :2]))
    torch.testing.assert_close(short.hidden, out.hidden[:1, :2])
    with pytest.raises(ValueError, match="causal"):
        model(
            AttentionLayerState(
                hidden=x, attention_mask=torch.ones(3, 3, dtype=torch.bool).triu(1)
            )
        )


def test_truncated_prefix_detaches_all_histories_and_discounted_statistics():
    model = config(
        no_gradient_transition_count=2, action_neurons=2, output_neurons=2
    ).build()
    x = torch.randn(2, 2, requires_grad=True)
    out = model(LayerState(x))
    out.hidden.sum().backward()
    assert model.block_model.grad_modes == [False, False, True]
    assert (
        model.step.initial_history.grad is None
        and model.step.initial_activation.grad is None
    )
    assert x.grad.abs().sum() > 0
    assert model.step.action.decay.grad.abs().sum() > 0


@pytest.mark.parametrize(
    "kwargs,key",
    [
        ({"history_length": 0}, "history_length"),
        ({"action_neurons": 3}, "action_neurons"),
        ({"output_neurons": False}, "output_neurons"),
        ({"neuron_hidden_dim": -1}, "neuron_hidden_dim"),
        ({"max_synchrony_elements": 1}, "max_synchrony_elements"),
    ],
)
def test_bad_capacities(kwargs, key):
    with pytest.raises((ValueError, TypeError), match=key):
        config(**kwargs).build()


def test_runtime_bank_bound_is_checked_before_attention():
    model = config(max_synchrony_elements=32).build()
    with pytest.raises(ValueError, match="max_synchrony_elements"):
        model(LayerState(torch.randn(1, 8, 2)))
    assert not model.block_model.calls


def test_decoder_state_is_causal_even_when_the_selected_block_is_pointwise():
    from emperor.transformer import TransformerDecoderLayerState

    model = _known_model()
    with pytest.raises(ValueError, match="causal|decoder"):
        model(TransformerDecoderLayerState(torch.ones(1, 3, 2, dtype=torch.double)))
    assert not model.block_model.calls
