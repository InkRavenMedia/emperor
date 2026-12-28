"""STRM equations, slow-only information paths and one-segment execution."""

from dataclasses import replace

import pytest
import torch

from emperor._validation import RecurrentSlotLayout
from emperor.attention import AttentionLayerState
from emperor.halting import AdaptiveComputationTimeConfig, HaltingHiddenStateModeOptions
from emperor.layers import (
    LayerNormPositionOptions,
    LayerState,
    MultiRateRecurrentConfig,
    NormalizationOptions,
)
from models._projection_model import default_adaptive_projection
from support.layers import _set_affine_parameters, linear_stack_config
from support.recurrent import FailingStochasticStateBlockConfig, RecordingBlockConfig


def _config(width=5, steps=3, **options):
    template = MultiRateRecurrentConfig(
        input_dim=width,
        output_dim=width,
        initial_iterations=steps,
        max_steps=steps,
        iteration_increment=1,
        forward_calls_before_iteration_increment=1,
        block_config=RecordingBlockConfig(),
        recurrent_layer_norm_position=LayerNormPositionOptions.DISABLED,
        recurrent_normalization=NormalizationOptions.RMS_NORM,
        minimum_rate=1 / 16,
        rms_epsilon=1e-5,
    )
    return replace(template, **options)


def _rms(x):
    return x / (x.square().mean(-1, keepdim=True) + 1e-5).sqrt()


def _oracle(hidden, scale, initial, *, depth, prefix):
    # D=5 and minimum rate 1/16 give exact successive halvings.
    coefficients = hidden.new_tensor([1, 0.5, 0.25, 0.125, 0.0625])
    working = initial.expand_as(hidden)
    history = []
    for tick in range(depth):
        with torch.set_grad_enabled(tick >= prefix):
            proposal_input = _rms(working) + hidden
            history.append(proposal_input)
            working = (1 - coefficients) * working + coefficients * (
                proposal_input * scale
            )
    # The equality boundary a=1/4 belongs to the slow set.
    return torch.nn.functional.pad(_rms(working[..., 2:]), (2, 0)), history


@pytest.mark.parametrize("tracked", [1, 2, 3])
def test_shared_updates_and_input_and_parameter_gradients(tracked):
    model = _config(gradient_transition_count=tracked).build().double().eval()
    initial = torch.tensor([2.0, -1.0, 3.0, 0.25, 0.875], dtype=torch.float64)
    with torch.no_grad():
        model.step.initial_state.copy_(initial)
        model.block_model.scale.fill_(0.85)
    x = torch.linspace(-1.5, 2, 30, dtype=torch.float64).view(2, 3, 5)
    x = x.transpose(0, 1).requires_grad_()
    expected_x = x.detach().clone().requires_grad_()
    expected_scale = x.new_tensor(0.85, requires_grad=True)
    expected, history = _oracle(
        expected_x, expected_scale, initial, depth=3, prefix=3 - tracked
    )
    result = model(LayerState(x))
    torch.testing.assert_close(result.hidden, expected)
    assert model.block_model.grad_modes == [False] * (3 - tracked) + [True] * tracked
    for call, proposal_input in zip(model.block_model.calls, history, strict=True):
        torch.testing.assert_close(call.hidden, proposal_input)
    weights = x.new_tensor([5, -2, 1.5, -1.1, 0.3])
    grads = torch.autograd.grad(
        (result.hidden * weights).sum(), (x, model.block_model.scale)
    )
    reference = torch.autograd.grad(
        (expected * weights).sum(), (expected_x, expected_scale)
    )
    for obtained, wanted in zip(grads, reference, strict=True):
        torch.testing.assert_close(obtained, wanted)


def test_constant_proposal_after_each_tick_keeps_fast_work_and_slow_readout():
    model = (
        _config(width=3, steps=2, block_config=linear_stack_config(3, bias_flag=True))
        .build()
        .eval()
    )
    _set_affine_parameters(
        model.block_model, torch.zeros(3, 3), torch.tensor([5.0, 8.0, 24.0])
    )
    model.step.initial_state.copy_(torch.tensor([2.0, 4.0, 8.0]))
    updates = []
    with model.step.register_forward_hook(
        lambda _, args, out: updates.append(out.working)
    ):
        result = model(LayerState(torch.ones(1, 3)))
    torch.testing.assert_close(updates[0], torch.tensor([[5.0, 5.0, 9.0]]))
    torch.testing.assert_close(updates[1], torch.tensor([[5.0, 5.75, 9.9375]]))
    expected = torch.nn.functional.pad(_rms(updates[1][:, 1:]), (1, 0))
    torch.testing.assert_close(result.hidden, expected)


@pytest.mark.parametrize("branched", [False, True])
def test_smooth_growth_matches_separate_depth_readouts_and_gradients(branched):
    controls = (
        {"gradient_transition_count": 2}
        if branched
        else {"no_gradient_transition_count": 0}
    )
    model = (
        _config(
            initial_iterations=2,
            forward_calls_before_iteration_increment=4,
            smooth_iteration_growth_flag=True,
            **controls,
        )
        .build()
        .double()
        .eval()
    )
    model.recurrent_iteration_schedule.forward_call_progress.fill_(4)
    x = torch.linspace(-1, 1, 10, dtype=torch.float64).view(2, 5).requires_grad_()
    result = model(LayerState(x, loss=x.new_tensor(2)))
    reference_x = x.detach().clone().requires_grad_()
    reference_scale = x.new_tensor(1.0, requires_grad=True)
    options = (reference_x, reference_scale, model.step.initial_state)
    source, _ = _oracle(*options, depth=2, prefix=0)
    target, _ = _oracle(*options, depth=3, prefix=int(branched))
    expected = (source + target) / 2
    torch.testing.assert_close(result.hidden, expected)
    torch.testing.assert_close(result.loss, x.new_tensor(2.625))
    actual = torch.autograd.grad(result.hidden.sum(), (x, model.block_model.scale))
    reference = torch.autograd.grad(expected.sum(), (reference_x, reference_scale))
    torch.testing.assert_close(actual, reference)


def test_low_precision_transition_keeps_float32_working_state():
    model = _config(steps=1).build().bfloat16().eval()
    model.step.initial_state.fill_(1)
    x = torch.full((2, 5), 1 / 64, dtype=torch.bfloat16)
    updates = []
    with model.step.register_forward_hook(
        lambda _, args, out: updates.append(out.working)
    ):
        output = model(LayerState(x)).hidden
    assert output.dtype == torch.bfloat16
    # This slow increment would round back to 1 in bfloat16.
    expected = torch.full((2,), 1 + 1 / 1024, dtype=torch.float32)
    torch.testing.assert_close(updates[0][:, -1], expected)


def test_fast_channels_are_invisible_to_immediate_readout_and_halt_but_reused():
    halting = AdaptiveComputationTimeConfig(
        halting_gate_config=linear_stack_config(5, output_dim=1, bias_flag=True),
        ponder_cost_weight=0.0,
        threshold=0.999,
        min_steps=1,
        hidden_state_mode=HaltingHiddenStateModeOptions.RAW,
    )
    model = (
        _config(steps=2, initialization_standard_deviation=0.0, halting_config=halting)
        .build()
        .eval()
    )
    gate = model.pipeline.halting.model.halting_gate_model
    # A gate that relies entirely on the fastest coordinate detects a leak.
    _set_affine_parameters(
        gate, torch.tensor([[1.0], [0.0], [0.0], [0.0], [0.0]]), torch.zeros(1)
    )
    gate_inputs = []
    readouts = []
    x = torch.tensor([[0.0, 0.0, 4.0, 8.0, 16.0], [100.0, 0.0, 4.0, 8.0, 16.0]])
    with (
        gate.register_forward_pre_hook(
            lambda _, args: gate_inputs.append(args[0].hidden)
        ),
        model.step.register_forward_hook(
            lambda _, args, out: readouts.append(out.output_hidden)
        ),
    ):
        model(LayerState(x))
    assert len(gate_inputs) == 1
    first = torch.nn.functional.pad(_rms(torch.ones(2, 3)), (2, 0))
    torch.testing.assert_close(gate_inputs[0], first)
    torch.testing.assert_close(readouts[0], first)
    # The next proposal sees the previous fast state in the normalization.
    inputs = model.block_model.calls[1].hidden
    assert not torch.equal(inputs[0, 2:], inputs[1, 2:])
    assert not torch.equal(readouts[1][0, 2:], readouts[1][1, 2:])


def test_rate_exponent_is_per_example_stable_across_tokens_and_ticks_and_eval_resets():
    model = _config(jitter_factor=2.0, initialization_standard_deviation=0.0).build()
    x = torch.ones(8, 3, 5)
    nominal = torch.tensor([1, 0.5, 0.25, 0.125, 0.0625])
    rates = []
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        exponent = 2 ** (2 * torch.rand(8, 1, 1) - 1)
        expected = nominal.pow(exponent).expand_as(x)
        torch.manual_seed(42)
        with model.step.register_forward_hook(
            lambda _, args, out: rates.append(out.rates.expand_as(x).clone())
        ):
            training = model(LayerState(x)).hidden
            model(LayerState(x))
            before_eval = torch.get_rng_state()
            model.eval()(LayerState(x))
            assert torch.equal(torch.get_rng_state(), before_eval)
    assert len(rates) == 9
    for actual in rates[:3]:
        torch.testing.assert_close(actual, expected)
    assert not torch.equal(rates[3], expected)
    for actual in rates[6:]:
        torch.testing.assert_close(actual, nominal.expand_as(x))
    # Some jittered channels cross the threshold. Only nominal rates select them.
    assert (expected[..., 2] > 0.25).any()
    assert training[..., 2:].count_nonzero() == 8 * 3 * 3
    assert training[..., :2].count_nonzero() == 0


def test_jitter_tracks_the_enclosing_batch_axis_for_sequence_first_inputs():
    model = _config(steps=1).build()
    x = torch.ones(3, 5, 5)
    with RecurrentSlotLayout.bind(3, batch_first=False):
        state = model.step.initialize_recurrent_state(LayerState(x))
    rates = state.rates.expand_as(x)
    torch.testing.assert_close(rates[0], rates[2])
    assert rates[0, :, -1].unique().numel() > 1


def test_explicit_cutoff_and_disabled_jitter_preserve_context_and_loss():
    model = _config(
        steps=1,
        initialization_standard_deviation=0.0,
        slow_readout_threshold=0.5,
        jitter_factor=1.0,
    ).build()
    padding = torch.tensor([[False, True, False]])
    caller_loss = torch.tensor(2.0, requires_grad=True)
    state = AttentionLayerState(
        hidden=torch.ones(1, 3, 5), loss=caller_loss, key_padding_mask=padding
    )
    before = torch.get_rng_state()
    result = model(state)
    assert result is state and result.key_padding_mask is padding
    assert torch.equal(before, torch.get_rng_state())
    slow = _rms(torch.tensor([0.5, 0.25, 0.125, 0.0625]))
    expected = torch.nn.functional.pad(slow, (1, 0)).expand(1, 3, 5)
    torch.testing.assert_close(result.hidden, expected)
    torch.testing.assert_close(result.loss, caller_loss + 0.25)
    assert torch.autograd.grad(result.loss, caller_loss)[0].item() == 1


@pytest.mark.parametrize("adaptive", [False, True])
def test_same_method_runs_plain_and_adaptive_stacks_and_restores_checkpoint(adaptive):
    block = linear_stack_config(32, bias_flag=True)
    if adaptive:
        block.layer_config.layer_model_config = default_adaptive_projection(
            hidden_dim=8, num_layers=2
        )
    template = _config(width=32, block_config=block, initial_iterations=2)
    model = template.build().eval()
    x = torch.linspace(0.125, 2, 64).view(2, 32).requires_grad_()
    calls = []
    with model.block_model.register_forward_hook(lambda *_: calls.append(1)):
        output = model(LayerState(x)).hidden
    assert len(calls) == 2 and output.shape == x.shape
    output.sum().backward()
    assert x.grad.isfinite().all() and x.grad.abs().sum() > 0
    module = model.block_model.layers[0].model
    if adaptive:
        module = module.adaptive_behaviour.bias_model
    assert any(
        p.grad is not None and p.grad.isfinite().all() and p.grad.abs().sum() > 0
        for p in module.parameters()
    )
    saved = model.state_dict()
    assert "step.initial_state" in saved
    resumed = template.build().eval()
    resumed.load_state_dict(saved, strict=True)
    assert resumed.recurrent_iteration_schedule.active_iterations == 3
    torch.testing.assert_close(
        resumed(LayerState(x)).hidden, model(LayerState(x)).hidden
    )


def test_failed_transition_rolls_back_jitter_buffers_caller_and_schedule():
    model = _config(
        initial_iterations=2,
        block_config=FailingStochasticStateBlockConfig(fail_on_transition_step=2),
    ).build()
    x = torch.randn(4, 5)
    state = LayerState(x)
    before = torch.get_rng_state()
    with pytest.raises(RuntimeError, match="target transition failed"):
        model(state)
    assert state.hidden is x and state.loss is None
    assert model.block_model.transition_step.item() == 0
    assert torch.equal(before, torch.get_rng_state())
    assert model.recurrent_iteration_schedule.active_iterations == 2
    model.block_model.cfg.fail_on_transition_step = None
    assert model(state).hidden.isfinite().all()
    assert model.recurrent_iteration_schedule.active_iterations == 3


@pytest.mark.parametrize(
    "key, value",
    [
        ("minimum_rate", 0.0),
        ("minimum_rate", 1.5),
        ("minimum_rate", float("nan")),
        ("slow_readout_threshold", 0.01),
        ("slow_readout_threshold", 1.5),
        ("jitter_factor", 0.99),
        ("jitter_factor", float("inf")),
        ("rms_epsilon", 0.0),
        ("initialization_standard_deviation", -1.0),
    ],
)
def test_invalid_values_rejected_before_sampling(key, value):
    before = torch.get_rng_state()
    with pytest.raises(ValueError, match=key):
        _config(**{key: value}).build()
    assert torch.equal(before, torch.get_rng_state())


def test_layer_width_binding_keeps_explicit_variant_defaults_and_caller_template():
    from emperor.layers import ActivationOptions, Layer, LayerConfig

    template = _config(
        width=4,
        minimum_rate=0.25,
        jitter_factor=1.0,
        initialization_standard_deviation=0.0,
    )
    layer = LayerConfig(
        input_dim=5,
        output_dim=5,
        activation=ActivationOptions.DISABLED,
        dropout_probability=0.0,
        layer_norm_position=LayerNormPositionOptions.DISABLED,
        normalization=NormalizationOptions.RMS_NORM,
        layer_model_config=template,
    ).build()
    assert layer.model.cfg.minimum_rate == 0.25
    assert (
        layer.model.cfg.jitter_factor == 1
        and not layer.model.step.initial_state.count_nonzero()
    )
    assert layer.model.input_dim == 5 and template.input_dim == 4
    x = torch.randn(2, 5)
    loss = torch.tensor(0.5, requires_grad=True)
    caller = LayerState(x, loss=loss)
    result = layer(caller)
    assert result is caller
    assert caller.hidden.shape == x.shape
    # Each of the three internal block calls contributes 0.25 exactly once.
    torch.testing.assert_close(caller.loss, loss + 0.75)
    torch.testing.assert_close(
        torch.autograd.grad(caller.loss, loss)[0], loss.new_ones(())
    )
    mask = torch.tensor([[False], [True]])
    masked = Layer.run_model_from_hidden(layer, x, input_mask=mask)
    torch.testing.assert_close(masked.hidden[1], caller.hidden[1])
    assert masked.hidden[0].count_nonzero() == 0
    torch.testing.assert_close(masked.loss, loss.new_tensor(0.75))


@pytest.mark.parametrize("kind", ["plain", "masked", "attention"])
def test_nested_recurrent_failure_restores_caller_before_outer_normalization(kind):
    from emperor.layers import ActivationOptions, Layer, LayerConfig

    template = _config(
        initial_iterations=2,
        block_config=FailingStochasticStateBlockConfig(fail_on_transition_step=2),
    )
    layer = LayerConfig(
        input_dim=5,
        output_dim=5,
        activation=ActivationOptions.DISABLED,
        dropout_probability=0.0,
        layer_norm_position=LayerNormPositionOptions.BEFORE,
        normalization=NormalizationOptions.RMS_NORM,
        layer_model_config=template,
    ).build()
    x = torch.arange(1.0, 11.0).view(2, 5).requires_grad_()
    mask = torch.tensor([[False], [True]]) if kind == "masked" else None
    padding = torch.tensor([[False, True]])
    if kind == "attention":
        x = x.unsqueeze(0)
    original = x.detach().clone()
    seed = x.new_tensor(1.25, requires_grad=True)
    callers = []

    def remember_caller(module, args):
        state = args[0]
        state.loss = seed
        callers.append(state)

    before = torch.get_rng_state()
    with (
        layer.register_forward_pre_hook(remember_caller),
        pytest.raises(RuntimeError, match="target transition failed"),
    ):
        if kind == "attention":
            layer(AttentionLayerState(x, key_padding_mask=padding))
        else:
            Layer.run_model_from_hidden(layer, x, input_mask=mask)
    (caller,) = callers
    assert caller.hidden is x and caller.loss is seed
    torch.testing.assert_close(caller.hidden, original)
    if kind == "masked":
        assert caller.input_mask is mask
    if kind == "attention":
        assert caller.key_padding_mask is padding
    assert torch.equal(before, torch.get_rng_state())
    assert layer.model.block_model.transition_step.item() == 0
    assert layer.model.recurrent_iteration_schedule.active_iterations == 2
    layer.model.block_model.cfg.fail_on_transition_step = None
    assert layer(caller) is caller and caller.hidden.isfinite().all()
    assert torch.autograd.grad(caller.loss, seed)[0].item() == 1
    assert layer.model.recurrent_iteration_schedule.active_iterations == 3


def test_direct_recurrence_keeps_enclosing_history_out_of_transition():
    from emperor.layers import AttentionResidualConfig

    residual = AttentionResidualConfig(
        residual_dim=5, block_size=1, rms_norm_epsilon=1e-5
    )
    block = replace(linear_stack_config(5).layer_config, residual_config=residual)
    model = _config(block_config=block).build().eval()
    x = torch.randn(2, 5)
    enclosing = residual.build().new_state(x)
    caller = LayerState(x, residual_state=enclosing)
    expected = model(LayerState(x))
    result = model(caller)
    assert result is caller and result.residual_state is enclosing
    assert len(enclosing.sources) == 1 and enclosing.initial_source is x
    torch.testing.assert_close(result.hidden, expected.hidden)


@pytest.mark.parametrize("inner_history", [True, False])
@pytest.mark.parametrize("use_residual", [True, False])
def test_nested_late_failure_keeps_depth_and_outer_residual_history(
    use_residual, inner_history
):
    from emperor.layers import ActivationOptions, AttentionResidualConfig, LayerConfig

    residual = AttentionResidualConfig(
        residual_dim=5, block_size=1, rms_norm_epsilon=1e-5
    )
    block = (
        replace(linear_stack_config(5).layer_config, residual_config=residual)
        if inner_history
        else RecordingBlockConfig()
    )
    layer = LayerConfig(
        input_dim=5,
        output_dim=5,
        activation=ActivationOptions.DISABLED,
        dropout_probability=0.0,
        layer_norm_position=LayerNormPositionOptions.AFTER,
        normalization=NormalizationOptions.RMS_NORM,
        residual_config=residual if use_residual else None,
        layer_model_config=_config(
            initial_iterations=2, gradient_transition_count=1, block_config=block
        ),
    ).build()
    x = torch.randn(2, 5)
    seed = x.new_tensor(0.75, requires_grad=True)
    enclosing = residual.build().new_state(x)
    caller = LayerState(x, loss=seed, residual_state=enclosing)
    schedule = layer.model.recurrent_iteration_schedule

    def fail_after_residual(module, inputs, output):
        # The inner call has advanced its schedule and the residual has run.
        assert schedule.active_iterations == 3
        raise RuntimeError("outer normalization failed")

    before = torch.get_rng_state()
    with (
        layer.pipeline.normalization.module.register_forward_hook(fail_after_residual),
        pytest.raises(RuntimeError, match="outer normalization failed"),
    ):
        layer(caller)
    assert caller.hidden is x and caller.loss is seed
    assert caller.residual_state is enclosing and len(enclosing.sources) == 1
    assert (
        torch.equal(before, torch.get_rng_state()) and schedule.active_iterations == 2
    )

    result = layer(caller)
    assert result is caller and schedule.active_iterations == 3
    torch.testing.assert_close(result.loss, seed if inner_history else seed + 0.5)
    assert torch.autograd.grad(result.loss, seed)[0].item() == 1
    if use_residual:
        assert len(result.residual_state.sources) == 2
        assert result.residual_state.initial_source is x
    else:
        assert result.residual_state is enclosing and len(enclosing.sources) == 1
