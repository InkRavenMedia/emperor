"""An analytic scalar energy distinguishes EBR descent from recurrent rewrites."""

from dataclasses import dataclass, replace

import pytest
import torch

from emperor._validation import RecurrentSlotLayout
from emperor.attention import AttentionLayerState, MixerAttentionConfig
from emperor.config import ConfigBase, optional_field
from emperor.layers import (
    ActivationOptions,
    AdditiveResidualConfig,
    AttentionResidualConfig,
    EnergyDescentRecurrentConfig,
    LayerNormPositionOptions,
    LayerState,
    NormalizationOptions,
    RecurrentCompressionConfig,
)
from emperor.nn import Module
from models._projection_model import default_adaptive_projection
from support.hierarchical_embedding import moe_config
from support.layers import _set_affine_parameters, linear_stack_config
from support.recurrent import FailingStochasticStateBlockConfig, RecordingBlockConfig
from tests.unit.test_recurrent_composition_blocks import _encoder_block, _self_attention


@dataclass
class _QuadraticConfig(ConfigBase):
    input_dim: int | None = optional_field("Input features.")
    output_dim: int | None = optional_field("Scalar energy.")
    auxiliary_flag: bool = False

    def _registry_owner(self):
        return _Quadratic


class _Quadratic(Module):
    def __init__(self, cfg, overrides=None):
        super().__init__()
        self.cfg = self._override_config(cfg, overrides)
        self.theta = torch.nn.Parameter(torch.tensor(1.0))
        self.calls = []

    def forward(self, state):
        self.calls.append(state.hidden.detach().clone())
        energy = self.theta * state.hidden.square().sum(-1, keepdim=True) / 2
        return replace(
            state,
            hidden=energy,
            loss=energy.mean() if self.cfg.auxiliary_flag else None,
        )


def _config(width=2, steps=1, **options):
    return replace(
        EnergyDescentRecurrentConfig(
            input_dim=width,
            output_dim=width,
            initial_iterations=steps,
            max_steps=steps,
            iteration_increment=1,
            forward_calls_before_iteration_increment=1,
            block_config=linear_stack_config(width),
            energy_head_config=_QuadraticConfig(),
            recurrent_layer_norm_position=LayerNormPositionOptions.DISABLED,
            recurrent_normalization=NormalizationOptions.RMS_NORM,
            step_size=0.5,
            rms_epsilon=1e-10,
        ),
        **options,
    )


def _identity_model(**options):
    template = _config(**options)
    model = template.build().double().eval()
    _set_affine_parameters(model.block_model, torch.eye(template.input_dim), None)
    (head,) = [child for child in model.modules() if isinstance(child, _Quadratic)]
    assert head.cfg.input_dim == template.input_dim and head.cfg.output_dim == 1
    assert template.energy_head_config.input_dim is None
    assert template.energy_head_config.output_dim is None
    return model, head


def _rms(hidden, axes=-1):
    return hidden / (hidden.square().mean(axes, keepdim=True) + 1e-10).sqrt()


def test_exact_descent_sign_projection_mixed_derivative_and_duplicate_invariance(
    monkeypatch,
):
    model, head = _identity_model()
    monkeypatch.setattr(torch, "randn_like", torch.ones_like)
    x = torch.tensor([[-1.0, 0.0]], dtype=torch.double, requires_grad=True)
    y = model(LayerState(x)).hidden
    expected = x.new_tensor([[1.0, 0.5]]) * (8 / 5) ** 0.5
    torch.testing.assert_close(y, expected)
    (derivative,) = torch.autograd.grad(y[0, 1], head.theta)
    torch.testing.assert_close(derivative, x.new_tensor(-(2**0.5) / (2 * 1.25**1.5)))
    duplicated = model(LayerState(x.expand(4, -1))).hidden
    torch.testing.assert_close(duplicated, expected.expand_as(duplicated))
    assert all(parameter.grad is None for parameter in model.parameters())


@pytest.mark.parametrize("tracked", [1, 2, 3])
@pytest.mark.parametrize("joint", [False, True])
def test_noisy_point_gradient_and_shared_suffix_match_closed_form(tracked, joint):
    model, head = _identity_model(
        steps=3,
        gradient_transition_count=tracked,
        noise_scale=0.25,
        step_size=0.375,
        initialization_standard_deviation=0.4,
        projection_over_sequence_flag=joint,
    )
    x = (
        torch.linspace(-1.5, 2, 12, dtype=torch.double)
        .reshape(2, 3, 2)
        .requires_grad_()
    )
    fixed = x.detach().clone().requires_grad_()
    theta = x.new_tensor(1.0, requires_grad=True)
    expected_inputs = []
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        z = torch.randn_like(x) * 0.4
        for tick in range(3):
            with torch.set_grad_enabled(tick >= 3 - tracked):
                u = _rms(z) + 0.25 * torch.randn_like(x)
                expected_inputs.append((u + fixed).reshape(-1, 2))
                # Analytic derivative of theta * sum((u + fixed)^2)/2.
                next_value = (1 - 0.375 * theta) * u - 0.375 * theta * fixed
                z = _rms(next_value, (-2, -1) if joint else -1)
        torch.manual_seed(42)
        result = model(LayerState(x)).hidden
    torch.testing.assert_close(result, z, atol=1e-11, rtol=1e-11)
    for seen, expected in zip(head.calls, expected_inputs, strict=True):
        torch.testing.assert_close(seen, expected)
    weights = x.new_tensor([0.75, -0.5])
    actual = torch.autograd.grad((result * weights).sum(), (x, head.theta))
    reference = torch.autograd.grad((z * weights).sum(), (fixed, theta))
    for obtained, expected in zip(actual, reference, strict=True):
        torch.testing.assert_close(obtained, expected, atol=1e-10, rtol=1e-10)


@pytest.mark.parametrize("context", [torch.no_grad, torch.inference_mode])
def test_evaluation_local_gradient_under_disabled_outer_autograd_and_fresh_reset(
    context,
):
    model, head = _identity_model(steps=2)
    head.theta.grad = torch.tensor(7.0, dtype=torch.double)
    with torch.random.fork_rng(devices=[]), context():
        torch.manual_seed(29)
        x = torch.tensor([[2.0, 0.5], [1.5, -0.25]], dtype=torch.double)
        expected = []
        for _ in range(2):
            z = torch.randn_like(x)
            for _ in range(2):
                z = _rms(0.5 * (_rms(z) - x))
            expected.append(z)
        torch.manual_seed(29)
        for reference in expected:
            output = model(LayerState(x)).hidden
            assert not output.requires_grad and not torch.is_grad_enabled()
            torch.testing.assert_close(output, reference)
    assert not torch.equal(*expected)
    assert head.theta.grad.item() == 7.0
    assert all(p.grad is None for p in model.block_model.parameters())


@pytest.mark.parametrize("batch_first", [False, True])
def test_padding_excluded_from_energy_and_board_projection(batch_first, monkeypatch):
    model, _ = _identity_model(projection_over_sequence_flag=True)
    monkeypatch.setattr(torch, "randn_like", torch.ones_like)
    x = torch.tensor(
        [[[-1, 0], [1, -3], [999, 999]], [[0, 1], [1, 2], [1, 3]]], dtype=torch.double
    )
    padding = torch.tensor([[False, False, True], [True, True, True]])
    source = (x if batch_first else x.transpose(0, 1)).requires_grad_()
    state = AttentionLayerState(hidden=source, key_padding_mask=padding)
    with RecurrentSlotLayout.bind(3, batch_first=batch_first):
        result = model(state)
    assert result.key_padding_mask is padding
    actual = result.hidden if batch_first else result.hidden.transpose(0, 1)
    expected = torch.zeros_like(x)
    expected[0, :2] = _rms((1 - x[0, :2]) / 2, (-2, -1))
    torch.testing.assert_close(actual, expected)
    (gradient,) = torch.autograd.grad(actual.sum(), source)
    assert (gradient if batch_first else gradient.transpose(0, 1))[
        padding
    ].count_nonzero() == 0


def test_reject_causal_energy_before_sampling():
    model, _ = _identity_model()
    mask = torch.ones(3, 3, dtype=torch.bool).triu(1)
    state = AttentionLayerState(
        hidden=torch.ones(2, 3, 2, dtype=torch.double), attention_mask=mask
    )
    before = torch.get_rng_state()
    with pytest.raises(ValueError, match="causal"):
        model(state)
    assert torch.equal(before, torch.get_rng_state())


def test_implicit_causal_attention_rejected_at_construction():
    attention = _self_attention(4, 3)
    attention.causal_attention_mask_flag = True
    with pytest.raises(ValueError, match="causal"):
        _config(width=4, block_config=_encoder_block(4, attention)).build()


@pytest.mark.parametrize("mixer", [False, True])
def test_contextual_energy_handles_masked_transformer_and_mixer_gradients(mixer):
    attention = (
        MixerAttentionConfig(
            embedding_dim=4,
            sequence_length=3,
            batch_first_flag=True,
            mixing_model_config=linear_stack_config(3),
        )
        if mixer
        else _self_attention(4, 3)
    )
    model = (
        _config(width=4, steps=2, block_config=_encoder_block(4, attention))
        .build()
        .eval()
    )
    x = torch.linspace(-1, 1, 24).reshape(2, 3, 4).requires_grad_()
    padding = torch.tensor([[False, False, True], [False, True, True]])
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(7)
        result = model(AttentionLayerState(hidden=x, key_padding_mask=padding))
        assert result.key_padding_mask is padding
        assert result.hidden[padding].count_nonzero() == 0
        result.hidden.sum().backward()
        assert x.grad.isfinite().all() and x.grad.abs().sum() > 0
        assert x.grad[padding].count_nonzero() == 0
        assert any(
            p.grad is not None and p.grad.abs().sum() > 0
            for p in model.block_model.parameters()
        )
        with torch.inference_mode():
            torch.manual_seed(7)
            # Caches and masks allocated under inference_mode must be safe to use locally.
            altered = x.masked_fill(padding.unsqueeze(-1), 1000)
            inference = model(
                AttentionLayerState(hidden=altered, key_padding_mask=padding.clone())
            )
        torch.testing.assert_close(inference.hidden, result.hidden)


@pytest.mark.parametrize("block_size,divisor", [(1, 9.0), (2, 4.0)])
def test_untracked_residual_history_carries_values_without_the_local_backward_graph(
    block_size, divisor
):
    model, head = _identity_model(
        steps=2,
        gradient_transition_count=1,
        initialization_standard_deviation=0.0,
        residual_config=AttentionResidualConfig(
            block_size=block_size, rms_norm_epsilon=1e-6
        ),
    )
    x = torch.tensor([[0.1, 1.3], [1.2, -0.4]], dtype=torch.double, requires_grad=True)
    actual = model(LayerState(x)).hidden
    # Zero attention queries assign equal weights. Tick one averages [0,x].
    # Tick two sees [0,detached x,q+x] or [0,detached x+q+x].
    first = _rms(-0.5 * x.detach() / 4)
    q = _rms(first)
    update = head.theta * (q + x + x.detach()) / divisor
    expected = _rms(q - 0.5 * update)
    torch.testing.assert_close(actual, expected)
    actual_grad = torch.autograd.grad(actual.sum(), (x, head.theta))
    expected_grad = torch.autograd.grad(expected.sum(), (x, head.theta))
    torch.testing.assert_close(actual_grad, expected_grad)
    with torch.inference_mode():
        replay = model(LayerState(x.clone())).hidden
    torch.testing.assert_close(replay, expected)


@pytest.mark.parametrize("tracked", [1, 2])
def test_block_auxiliary_loss_preserved_and_projector_loss_rejected(tracked):
    model = _config(
        steps=2, gradient_transition_count=tracked, block_config=RecordingBlockConfig()
    ).build()
    loss = torch.tensor(0.125, requires_grad=True)
    result = model(LayerState(torch.ones(3, 2), loss=loss))
    torch.testing.assert_close(result.loss, loss + 0.5)
    assert torch.autograd.grad(result.loss, loss)[0].item() == 1
    with pytest.raises(ValueError, match="loss"):
        _config(energy_head_config=_QuadraticConfig(auxiliary_flag=True)).build()(
            LayerState(torch.ones(3, 2))
        )
    with pytest.raises(ValueError, match="1 features"):
        _config(energy_head_config=RecordingBlockConfig()).build()(
            LayerState(torch.ones(3, 2))
        )


@pytest.mark.parametrize(
    "option", ["LINEAR", "LINEAR_STACK", "ADAPTIVE_LINEAR", "ADAPTIVE_LINEAR_STACK"]
)
def test_configured_energy_head_shares_one_projection_across_ticks(option):
    from models._recurrent_projection import (
        RecurrentProjectionModelConfig,
        RecurrentProjectionModelOptions,
    )

    block = linear_stack_config(4, bias_flag=True)
    block.layer_config.activation = ActivationOptions.SILU
    block.num_layers = 2
    role = RecurrentProjectionModelConfig(
        model_option=RecurrentProjectionModelOptions[option],
        stack_num_layers=2 if option.endswith("STACK") else None,
        generator_hidden_dim=7 if "ADAPTIVE" in option else None,
    )
    model = _config(
        width=4, steps=2, block_config=block, energy_head_config=role
    ).build()
    inputs = torch.linspace(-1, 1, 24).view(2, 3, 4).requires_grad_()
    calls = []
    with model.step.energy_head.register_forward_hook(
        lambda _, args, out: calls.append(out.shape)
    ):
        output = model(LayerState(inputs)).hidden
    assert calls == [(2, 3, 1), (2, 3, 1)]
    output.sum().backward()
    assert inputs.grad.isfinite().all() and inputs.grad.abs().sum() > 0
    assert any(
        p.grad is not None and p.grad.abs().sum() > 0
        for p in model.step.energy_head.parameters()
    )


def test_compressed_block_and_residual_keep_the_descent_on_the_full_sequence():
    model = _config(
        steps=2,
        block_config=RecordingBlockConfig(),
        compression_config=RecurrentCompressionConfig(max_slots=3),
        residual_config=AdditiveResidualConfig(),
        projection_over_sequence_flag=True,
    ).build()
    x = torch.linspace(-1, 1, 32).view(2, 8, 2).requires_grad_()
    result = model(LayerState(x))
    assert [call.hidden.shape for call in model.block_model.calls] == [(2, 3, 2)] * 2
    assert result.hidden.shape == x.shape
    result.hidden.sum().backward()
    assert x.grad.isfinite().all() and x.grad.abs().sum() > 0
    assert model.step.compressor.scorer.weight_params.grad.abs().sum() > 0


@pytest.mark.parametrize("adaptive", [False, True])
def test_sequence_of_expert_rows_supports_mixed_derivatives(adaptive):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(47)
        model = (
            _config(
                width=32,
                steps=2,
                block_config=moe_config(32, 32, adaptive=adaptive),
                energy_head_config=None,
            )
            .build()
            .eval()
        )
        x = torch.randn(2, 4, 32, requires_grad=True)
        result = model(LayerState(x))
    assert result.hidden.shape == x.shape and result.loss is not None
    result.hidden.sum().backward()
    assert x.grad.isfinite().all() and x.grad.abs().sum() > 0
    assert any(
        p.grad is not None and p.grad.abs().sum() > 0
        for p in model.block_model.parameters()
    )


@pytest.mark.parametrize("adaptive", [False, True])
@pytest.mark.parametrize(
    "context", [torch.enable_grad, torch.no_grad, torch.inference_mode]
)
def test_fully_padded_expert_energy_skips_routing_without_losing_the_local_derivative(
    adaptive, context
):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(715)
        model = (
            _config(
                width=32,
                steps=2,
                block_config=moe_config(32, 32, adaptive=adaptive),
                energy_head_config=None,
            )
            .build()
            .eval()
        )
        with context():
            x = torch.randn(2, 3, 32)
            padding = torch.ones(2, 3, dtype=torch.bool)
            empty = model(AttentionLayerState(x, key_padding_mask=padding))
            torch.testing.assert_close(empty.hidden, torch.zeros_like(x))
            assert empty.loss is None
            assert empty.key_padding_mask is padding and padding.all()
            if not torch.is_grad_enabled():
                assert not empty.hidden.requires_grad

            # One valid site must still reach the experts and produce their loss.
            partial = padding.clone()
            partial[0, 0] = False
            active = model(AttentionLayerState(x, key_padding_mask=partial))
            assert active.loss is not None and active.loss.isfinite().all()
            assert active.hidden[0, 0].isfinite().all() and active.hidden[0, 0].any()
            assert not active.hidden[partial].any()
        assert all(parameter.grad is None for parameter in model.parameters())


@pytest.mark.parametrize("adaptive", [False, True])
@pytest.mark.parametrize("shape", [(2, 32), (2, 3, 32)])
def test_default_nonlinear_energy_runs_plain_and_adaptive_stacks_and_resumes(
    adaptive, shape
):
    block = linear_stack_config(32, bias_flag=True)
    if adaptive:
        block.layer_config.layer_model_config = default_adaptive_projection(
            hidden_dim=8, num_layers=2
        )
    template = _config(
        width=32,
        steps=3,
        initial_iterations=2,
        block_config=block,
        energy_head_config=None,
    )
    model = template.build().eval()
    x = torch.linspace(0.125, 2, torch.Size(shape).numel()).view(shape).requires_grad_()
    calls = []
    with model.block_model.register_forward_hook(lambda *_: calls.append(1)):
        y = model(LayerState(x)).hidden
    assert len(calls) == 2 and y.shape == x.shape
    y.sum().backward()
    assert x.grad.isfinite().all() and x.grad.abs().sum() > 0
    layer = model.block_model.layers[0].model
    if adaptive:
        layer = layer.adaptive_behaviour.bias_model
    for module in (layer, model.step.energy_head):
        assert any(
            p.grad is not None and p.grad.isfinite().all() and p.grad.abs().sum() > 0
            for p in module.parameters()
        )
    resumed = template.build().eval()
    resumed.load_state_dict(model.state_dict(), strict=True)
    assert resumed.recurrent_iteration_schedule.active_iterations == 3
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(20)
        expected = model(LayerState(x)).hidden
        torch.manual_seed(20)
        torch.testing.assert_close(resumed(LayerState(x)).hidden, expected)


def test_failed_transition_rolls_back_state_schedule_and_noise():
    model = _config(
        steps=3,
        initial_iterations=2,
        noise_scale=0.125,
        block_config=FailingStochasticStateBlockConfig(fail_on_transition_step=2),
    ).build()
    x = torch.randn(4, 2)
    caller = LayerState(x)
    before = torch.get_rng_state()
    with pytest.raises(RuntimeError, match="target transition failed"):
        model(caller)
    assert caller.hidden is x and caller.loss is None
    assert torch.equal(before, torch.get_rng_state())
    assert model.block_model.transition_step.item() == 0
    assert model.recurrent_iteration_schedule.active_iterations == 2
    model.block_model.cfg.fail_on_transition_step = None
    assert model(caller).hidden.isfinite().all()
    assert model.recurrent_iteration_schedule.active_iterations == 3


@pytest.mark.parametrize(
    "key,value",
    [
        ("step_size", 0.0),
        ("step_size", float("nan")),
        ("noise_scale", -0.25),
        ("noise_scale", float("inf")),
        ("rms_epsilon", 0.0),
        ("initialization_standard_deviation", -1.0),
        ("projection_over_sequence_flag", 1),
        ("reinject_original_hidden_flag", True),
        ("energy_head_config", "linear"),
    ],
)
def test_invalid_options_rejected_before_sampling(key, value):
    before = torch.get_rng_state()
    with pytest.raises((ValueError, TypeError), match=key):
        _config(**{key: value}).build()
    assert torch.equal(before, torch.get_rng_state())
