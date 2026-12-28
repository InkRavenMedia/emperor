"""Hand-computed task-code gradients and support-only episodic search."""

import math
from contextvars import Context
from copy import deepcopy
from dataclasses import replace

import pytest
import torch

from emperor._validation import DistributedForward
from emperor.halting import ContinuousStabilityConfig, StoppingSession, TaskReadout
from emperor.layers import (
    AdditiveResidualConfig,
    LatentProgramLayerState,
    LatentProgramRecurrentConfig,
    LayerNormPositionOptions,
    LayerState,
    NormalizationOptions,
)
from emperor.linears import LinearLayerConfig
from emperor.nn import TaskReadoutContext
from support.hierarchical_embedding import adaptive_stack, moe_config
from support.layers import linear_stack_config
from support.recurrent import FailingStochasticStateBlockConfig, RecordingBlockConfig


def _config(width=1, steps=1, **options):
    return replace(
        LatentProgramRecurrentConfig(
            input_dim=width,
            output_dim=width,
            initial_iterations=steps,
            max_steps=steps,
            iteration_increment=1,
            forward_calls_before_iteration_increment=1,
            block_config=RecordingBlockConfig(),
            recurrent_layer_norm_position=LayerNormPositionOptions.DISABLED,
            recurrent_normalization=NormalizationOptions.RMS_NORM,
            pair_encoder_config=LinearLayerConfig(bias_flag=True),
            step_size=0.5,
        ),
        **options,
    )


def _identity(**options):
    model = _config(**options).build().double().eval()
    with torch.no_grad():
        for p in model.step.pair_encoder.parameters():
            p.zero_()
    return model


def _episode():
    return LatentProgramLayerState(
        torch.tensor([[5.0]], dtype=torch.double),
        support_inputs=torch.tensor([[[1.0], [2.0]]], dtype=torch.double),
        support_outputs=torch.tensor([[[3.0], [4.0]]], dtype=torch.double),
    )


@pytest.mark.parametrize("context", [torch.no_grad, torch.inference_mode])
@pytest.mark.parametrize(
    "lr, expected, score, iteration", [(0.5, 2.0, 0.0, 1), (1.5, 0.0, -4.0, 0)]
)
def test_exact_support_gradient_and_best_candidate_in_frozen_mode(
    context, lr, expected, score, iteration
):
    model = _identity(step_size=lr)
    model.block_model.scale.grad = torch.tensor(42.0, dtype=torch.double)
    before = deepcopy(model.state_dict())
    with context():
        state = _episode()
        state.loss = state.hidden.new_tensor(3.0)
        initial = deepcopy(state)
        out = model(state)
    assert out is state
    # Sum of the two log likelihood gradients is four. Averaging gives two.
    x = initial.hidden
    torch.testing.assert_close(out.task_code, x.new_tensor([[expected]]))
    torch.testing.assert_close(out.support_score, x.new_tensor([score]))
    assert out.best_iteration.tolist() == [iteration]
    torch.testing.assert_close(out.hidden, x + expected)
    assert out.loss.item() == pytest.approx(3.25)
    assert not out.task_code.requires_grad and not out.hidden.requires_grad
    assert not out.support_score.requires_grad
    assert model.block_model.scale.grad.item() == 42
    for name, p in model.named_parameters():
        torch.testing.assert_close(p, before[name])
    assert [s.hidden.size(0) for s in model.block_model.calls] == [2, 2, 1]
    torch.testing.assert_close(
        model.block_model.calls[0].hidden, initial.support_inputs[0]
    )
    torch.testing.assert_close(
        model.block_model.calls[1].hidden, initial.support_inputs[0] + 4 * lr
    )
    # The only query decode is performed after selecting the winner.
    torch.testing.assert_close(model.block_model.calls[2].hidden, x + expected)
    assert not hasattr(model.block_model.calls[0], "support_outputs")


def test_intermediate_incumbent_beats_the_initial_and_terminal_codes():
    model = _identity(steps=2, num_classes=2, step_size=1.6)
    x = torch.zeros(1, 1, dtype=torch.double)
    state = LatentProgramLayerState(
        x,
        support_inputs=x[:, None, :],
        support_outputs=torch.zeros(1, 1, dtype=torch.long),
    )

    def logits(y, mask):
        assert mask is None
        return torch.cat((y - y**4, torch.zeros_like(y)), dim=1)

    # At zero the log-likelihood slope is 1/2. At .8 the next step overshoots.
    with TaskReadout.bind(logits):
        out = model(state)
    assert out.best_iteration.tolist() == [1]
    assert out.task_code.item() == pytest.approx(0.8)
    assert out.hidden.item() == pytest.approx(0.8)
    assert out.support_score.item() == pytest.approx(
        -math.log1p(math.exp(-(0.8 - 0.8**4)))
    )
    assert len(model.block_model.calls) == 4
    assert model.block_model.calls[-2].hidden.item() < 0.2


def test_initial_encoder_averages_only_valid_pairs_and_preserves_input_gradients():
    model = _identity(step_size=2.0)
    with torch.no_grad():
        # Select the last channel of [support input, support output].
        model.step.pair_encoder.model.weight_params[1, 0].fill_(1)
    x = torch.zeros(2, 1, dtype=torch.double)
    a = x.new_tensor([[[1], [2]], [[3], [float("nan")]]])
    b = x.new_tensor([[[3], [7]], [[6], [100]]], requires_grad=True)
    mask = torch.tensor([[True, True], [True, False]])
    result = model(
        LatentProgramLayerState(
            x, support_inputs=a, support_outputs=b, support_mask=mask
        )
    )
    # First update overshoots, second ties. The earliest candidate wins both.
    torch.testing.assert_close(result.task_code, x.new_tensor([[5], [6]]))
    assert result.best_iteration.tolist() == [0, 0]
    (gradient,) = torch.autograd.grad(result.hidden.sum(), b)
    torch.testing.assert_close(gradient, x.new_tensor([[[0.5], [0.5]], [[1], [0]]]))


def test_each_task_keeps_its_own_winning_iteration_and_matching_score():
    model = _identity(step_size=0.8)
    x = torch.zeros(2, 1, dtype=torch.double)
    a = x.new_zeros((2, 3, 1))
    b = a + 2.0
    mask = torch.tensor([[False, True, False], [True, True, True]])
    result = model(
        LatentProgramLayerState(
            x, support_inputs=a, support_outputs=b, support_mask=mask
        )
    )
    # One support gives z1=1.6. Three give z1=4.8, a worse fit than zero.
    torch.testing.assert_close(result.task_code, x.new_tensor([[1.6], [0]]))
    torch.testing.assert_close(result.support_score, x.new_tensor([-0.08, -6]))
    assert result.best_iteration.tolist() == [1, 0]


def test_identical_stateless_residual_pipeline_scores_support_and_decodes_query():
    model = _identity(step_size=0.25, residual_config=AdditiveResidualConfig())
    x = torch.tensor([[5.0]], dtype=torch.double)
    state = LatentProgramLayerState(
        x,
        support_inputs=x.new_ones((1, 1, 1)),
        support_outputs=x.new_full((1, 1, 1), 4.0),
    )
    result = model(state)
    # F(x+z)=2(x+z). The first gradient is 4, solving the support example.
    assert result.task_code.item() == pytest.approx(1.0)
    assert result.support_score.item() == pytest.approx(0.0)
    assert result.hidden.item() == pytest.approx(12.0)


def test_conflicting_support_tasks_masked_padding_permutation_and_query_isolation():
    model = _identity()
    x = torch.tensor([[[5.0], [10.0]], [[1.0], [2.0]]], dtype=torch.double)
    a = x.new_tensor([[[1.0], [2.0], [torch.nan]], [[4.0], [torch.inf], [2.0]]])
    b = x.new_tensor([[[3.0], [4.0], [torch.inf]], [[1.0], [torch.nan], [-1.0]]])
    m = torch.tensor([[True, True, False], [True, False, True]])
    state = LatentProgramLayerState(
        x, support_inputs=a, support_outputs=b, support_mask=m
    )
    out = model(state)
    torch.testing.assert_close(out.task_code, x.new_tensor([[2.0], [-3.0]]))
    torch.testing.assert_close(out.hidden, x + out.task_code[:, None])
    assert all(
        s.hidden.shape == (4, 1) and s.hidden.isfinite().all()
        for s in model.block_model.calls
    )
    changed = replace(
        state,
        hidden=x.flip(0) + 99,
        support_inputs=a.flip((0, 1)),
        support_outputs=b.flip((0, 1)),
        support_mask=m.flip((0, 1)),
    )
    old_code = out.task_code.clone()
    out2 = model(changed)
    torch.testing.assert_close(out2.task_code, old_code.flip(0))
    torch.testing.assert_close(out2.hidden, x.flip(0) + 99 + out2.task_code[:, None])
    state.task_code.fill_(999)
    state.hidden = x
    state.support_outputs = a
    again = model(state)
    torch.testing.assert_close(again.task_code, torch.zeros_like(old_code))
    assert again.best_iteration.tolist() == [0, 0]
    torch.testing.assert_close(again.hidden, x)


def test_task_readout_context_restores_mask_and_modules_after_a_nested_failure():
    class Readout(torch.nn.Module):
        def forward(self, hidden, padding):
            return hidden.squeeze(-1)

    def continuous(hidden, padding):
        assert padding is None
        return projection(hidden)

    inner = Readout()
    projection = torch.nn.Identity()
    valid = torch.tensor([[True, False], [False, True]])
    active = torch.ones(2, dtype=torch.bool)
    with TaskReadoutContext.bind(continuous, valid, modules=(None, projection)):
        assert TaskReadout.require() is continuous
        assert TaskReadout.bound_modules() == (projection,)
        with pytest.raises(ValueError, match="bound task readout"):
            Context().run(TaskReadout.require)
        with pytest.raises(RuntimeError, match="interrupted"):
            with TaskReadout.bind(inner):
                assert TaskReadoutContext.spatial_mask.get() is None
                assert TaskReadoutContext.require() is inner
                assert TaskReadoutContext.bound_modules() == (inner,)
                raise RuntimeError("interrupted")
        assert TaskReadout.spatial_mask.get() is valid
        assert TaskReadoutContext.bound_modules() == (projection,)
        session = StoppingSession(ContinuousStabilityConfig())
        initial = torch.ones(2, 2, 1)
        assert session.update(initial, active).tolist() == [False, False]
        changed = torch.tensor([[[1.0], [99.0]], [[1.0], [2.0]]])
        assert session.update(changed, active).tolist() == [True, False]

    for api in (TaskReadoutContext, TaskReadout):
        assert api.bound_modules() == ()
        assert api.spatial_mask.get() is None
        with pytest.raises(ValueError, match="bound task readout"):
            api.require()


def test_task_readout_context_dispatches_subclass_validation_locally():
    class DisabledValidator(TaskReadoutContext.VALIDATOR):
        @staticmethod
        def validate_readout_binding(binding, operation):
            raise RuntimeError("readout disabled")

    class DisabledReadout(TaskReadoutContext):
        VALIDATOR = DisabledValidator

    def logits(y, mask):
        return torch.cat((y, -y), dim=1)

    with TaskReadout.bind(logits):
        with pytest.raises(RuntimeError, match="readout disabled"):
            DisabledReadout.require()
        assert TaskReadoutContext.require() is logits


def test_task_readout_context_rechecks_conditional_modules_without_recursion(
    monkeypatch,
):
    visits = []

    class ConditionalValidator:
        @staticmethod
        def validate_conditional_forward(module):
            visits.append(TaskReadout.require() is module)
            if module.training:
                raise ValueError("conditional child")

    class Readout(torch.nn.Module):
        VALIDATOR = ConditionalValidator

        def forward(self, hidden, padding):
            return torch.cat((hidden, -hidden), dim=-1)

    readout = Readout()
    DistributedForward.register(readout)
    monkeypatch.setattr(torch.distributed, "is_available", lambda: True)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    with TaskReadout.bind(readout):
        with pytest.raises(ValueError, match="conditional child"):
            TaskReadoutContext.require()
        assert TaskReadoutContext.bound_modules() == (readout,)
        readout.eval()
        assert TaskReadoutContext.require() is readout
        assert visits == [True, True]
    with pytest.raises(
        ValueError, match="Prediction stopping requires a bound task readout"
    ):
        TaskReadout.require()


def test_task_readout_context_drives_categorical_search_and_restores_legacy_scores():
    def logits(y, mask):
        return torch.cat((y, -y), dim=1)

    def reversed_logits(y, mask):
        return logits(y, mask).flip(1)

    model = _identity(num_classes=2, step_size=1.0)
    x = torch.zeros(1, 1, dtype=torch.double)
    inputs = LatentProgramLayerState(
        x,
        support_inputs=x[:, None],
        support_outputs=torch.zeros(1, 1, dtype=torch.long),
    )
    with TaskReadout.bind(logits):
        with TaskReadoutContext.bind(reversed_logits):
            assert model(replace(inputs)).task_code.item() == pytest.approx(-1)
        assert model(replace(inputs)).task_code.item() == pytest.approx(1)
    with pytest.raises(ValueError, match="bound task readout"):
        model(inputs)
    assert inputs.task_code is None and inputs.hidden is x


def test_one_hot_pairs_use_only_valid_support_labels_and_bound_log_likelihood():
    model = _identity(num_classes=2, step_size=1.0)
    x = torch.tensor([[5.0], [-5.0]], dtype=torch.double)
    state = LatentProgramLayerState(
        x,
        support_inputs=x.new_tensor([[[0], [torch.nan]], [[0], [torch.nan]]]),
        support_outputs=torch.tensor([[0, 99], [1, -10]]),
        support_mask=torch.tensor([[True, False], [True, False]]),
    )
    examples = []

    def logits(y, mask):
        assert mask is None and y.shape == (2, 1)
        return torch.cat((y, -y), dim=1)

    with (
        model.step.pair_encoder.register_forward_pre_hook(
            lambda module, args: examples.append(args[0])
        ),
        TaskReadout.bind(logits),
        torch.inference_mode(),
    ):
        out = model(state)
    assert len(examples) == 1
    torch.testing.assert_close(examples[0], x.new_tensor([[0, 1, 0], [0, 0, 1]]))
    torch.testing.assert_close(out.task_code, x.new_tensor([[1], [-1]]))
    torch.testing.assert_close(out.hidden, x.new_tensor([[6], [-6]]))
    torch.testing.assert_close(
        out.support_score, x.new_full((2,), -math.log1p(math.exp(-2)))
    )
    with pytest.raises(ValueError, match="readout"):
        model(state)


@pytest.mark.parametrize(
    "kind,message",
    [
        ("shape", "logits"),
        ("detached", "differentiable"),
        ("constant", "depend"),
        ("stochastic", "repeatable"),
        ("infinite", "finite"),
    ],
)
def test_invalid_readout_rolls_back_without_answer_or_schedule_change(kind, message):
    model = _identity(steps=2, initial_iterations=1, num_classes=2)
    state = replace(_episode(), support_outputs=torch.zeros(1, 2, dtype=torch.long))

    def logits(y, mask):
        scores = torch.cat((y, -y), dim=1)
        if kind == "shape":
            return y
        if kind == "detached":
            return scores.detach()
        if kind == "constant":
            return torch.ones_like(scores, requires_grad=True)
        if kind == "stochastic":
            return scores + torch.rand_like(scores)
        return torch.full_like(scores, torch.inf)

    rng = torch.get_rng_state()
    with (
        TaskReadout.bind(logits),
        pytest.raises((ValueError, FloatingPointError), match=message),
    ):
        model(state)
    assert model.recurrent_iteration_schedule.active_iterations == 1
    assert state.hidden.item() == 5 and state.task_code is None
    assert torch.equal(torch.get_rng_state(), rng)


@pytest.mark.parametrize("stop,db,da", [(True, 1.0, 6.0), (False, 0.5, 7.0)])
def test_search_direction_stop_preserves_encoder_identity_path(stop, db, da):
    model = _identity(stop_update_gradient_flag=stop)
    x = torch.tensor([[5.0]], dtype=torch.double, requires_grad=True)
    state = LatentProgramLayerState(
        x,
        support_inputs=x.new_zeros(1, 1, 1),
        support_outputs=x.new_full((1, 1, 1), 2.0),
    )
    out = model(state)
    assert out.hidden.item() == pytest.approx(6.0)
    # z = b + .5 a (2 - ab), response a (5 + z), at a=1,b=0.
    bias = model.step.pair_encoder.model.bias_params
    dx, grad_b, grad_a = torch.autograd.grad(
        out.hidden.sum(), (x, bias, model.block_model.scale)
    )
    assert (dx.item(), grad_b.item(), grad_a.item()) == pytest.approx((1.0, db, da))
    assert all(p.grad is None for p in model.parameters())


def test_gradient_suffix_cuts_earlier_code_but_not_query_or_caller_loss():
    model = _identity(
        steps=2,
        gradient_transition_count=1,
        step_size=0.25,
        stop_update_gradient_flag=False,
    )
    state = _episode()
    x = state.hidden.requires_grad_()
    caller = x.new_tensor(7.0, requires_grad=True)
    state.loss = caller
    out = model(state)
    bias = model.step.pair_encoder.model.bias_params
    grads = torch.autograd.grad(
        out.hidden.sum() + out.loss,
        (x, caller, bias, model.block_model.scale),
        allow_unused=True,
    )
    assert grads[0].item() == 1 and grads[1].item() == 1 and grads[2] is None
    assert grads[3] is not None
    assert out.task_code.item() == pytest.approx(1.5)


@pytest.mark.parametrize("expert", [False, True])
@pytest.mark.parametrize("adaptive", [False, True])
def test_configured_stacks_execute_and_receive_gradients_across_strict_resume(
    adaptive, expert
):
    if expert:
        block = moe_config(32, 32, adaptive=adaptive)
    else:
        block = adaptive_stack(32, 32) if adaptive else linear_stack_config(32)
    template = _config(
        width=32,
        steps=3,
        initial_iterations=2,
        block_config=block,
        pair_encoder_config=linear_stack_config(32),
    )
    before = deepcopy(template)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(127)
        model = template.build().eval()
        x = torch.randn(2, 2, 32, requires_grad=True)
        state = LatentProgramLayerState(
            x,
            support_inputs=torch.randn(2, 3, 32),
            support_outputs=torch.randn(2, 3, 32),
        )
    calls = []
    with model.block_model.register_forward_hook(
        lambda _, args, out: calls.append(out.hidden.shape)
    ):
        out = model(replace(state))
    assert calls == [(6, 32)] * 3 + [(4, 32)]
    assert template == before and not model.requires_sequence_input
    out.hidden.square().mean().backward()
    assert x.grad.isfinite().all() and x.grad.abs().sum() > 0
    for module in (model.block_model, model.step.pair_encoder):
        assert any(
            p.grad is not None and p.grad.isfinite().all() and p.grad.abs().sum() > 0
            for p in module.parameters()
        )
    restored = template.build().eval()
    restored.load_state_dict(model.state_dict(), strict=True)
    assert restored.recurrent_iteration_schedule.active_iterations == 3
    with torch.inference_mode():
        actual = restored(replace(state))
        reference = model(replace(state))
    torch.testing.assert_close(actual.hidden, reference.hidden)
    torch.testing.assert_close(actual.support_score, reference.support_score)
    torch.testing.assert_close(actual.best_iteration, reference.best_iteration)


@pytest.mark.parametrize(
    "change,message",
    [
        ({"step_size": 0}, "step_size"),
        ({"step_size": float("inf")}, "step_size"),
        ({"step_size": True}, "step_size"),
        ({"stop_update_gradient_flag": 0}, "stop_update_gradient_flag"),
        ({"max_support_pairs": -1}, "max_support_pairs"),
        ({"max_episode_elements": True}, "max_episode_elements"),
        ({"num_classes": 1}, "num_classes"),
        ({"num_classes": 100_000_000}, "max_episode_elements"),
        ({"block_config": moe_config(1, 1, capacity=0.5)}, "capacity_factor"),
        ({"reinject_original_hidden_flag": True}, "reinject_original_hidden_flag"),
        ({"pair_encoder_config": object()}, "pair_encoder_config"),
    ],
)
def test_invalid_configurations_fail_before_search(change, message):
    with pytest.raises((TypeError, ValueError), match=message):
        _config(**change).build()


@pytest.mark.parametrize(
    "options,change,message",
    [
        ({"max_support_pairs": 1}, {}, "max_support_pairs"),
        ({"max_episode_elements": 3}, {}, "max_episode_elements"),
        ({}, {"support_mask": torch.zeros(1, 2, dtype=torch.bool)}, "valid"),
        ({}, {"support_mask": torch.tensor([[0, 1]])}, "support_mask"),
        ({}, {"support_mask": torch.tensor([[True]])}, "support_mask"),
        ({}, {"support_inputs": torch.zeros(1, 2)}, "support_inputs"),
        ({}, {"support_outputs": torch.zeros(1, 2)}, "support_outputs"),
        (
            {},
            {"support_outputs": torch.full((1, 2, 1), torch.nan, dtype=torch.double)},
            "finite",
        ),
        (
            {"num_classes": 2},
            {"support_outputs": torch.tensor([[0, 2]])},
            "support_outputs",
        ),
        (
            {"num_classes": 2},
            {"support_outputs": torch.tensor([[0.0, 1.0]])},
            "support_outputs",
        ),
    ],
)
def test_invalid_episodes_are_rejected_before_decoder_execution(
    options, change, message
):
    model = _identity(**options)
    state = replace(_episode(), **change)
    with pytest.raises((TypeError, ValueError, FloatingPointError), match=message):
        model(state)
    assert not model.block_model.calls


@pytest.mark.parametrize("as_method", [False, True])
def test_bound_readout_is_frozen_and_its_failed_state_is_rolled_back(as_method):
    class Readout(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("calls", torch.zeros((), dtype=torch.double))

        def forward(self, hidden, mask):
            self.calls.add_(1)
            return torch.cat((hidden + self.calls, -hidden), dim=-1)

    readout = Readout()
    model = _identity(steps=2, initial_iterations=1, num_classes=2)
    state = replace(_episode(), support_outputs=torch.zeros(1, 2, dtype=torch.long))
    binding = (
        TaskReadout.bind(readout.forward, modules=(readout,))
        if as_method
        else TaskReadout.bind(readout)
    )
    with binding:
        with pytest.raises(ValueError, match=r"eval\("):
            model(state)
        readout.eval()
        with pytest.raises(ValueError, match="repeatable"):
            model(state)
    assert readout.calls.item() == 0
    assert state.hidden.item() == 5 and state.task_code is None
    assert model.recurrent_iteration_schedule.active_iterations == 1


def test_eval_only_requires_real_episodes_and_fixed_weights():
    model = _identity()
    with pytest.raises((ValueError, TypeError), match="LatentProgramLayerState"):
        model(LayerState(_episode().hidden))
    model.train()
    with pytest.raises(ValueError, match=r"eval\("):
        model(_episode())
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    out = model(_episode())
    assert out.hidden.item() == pytest.approx(7.0)
    assert not out.hidden.requires_grad


def test_failure_rolls_back_rng_processor_state_and_caller():
    cfg = _config(
        steps=2, initial_iterations=1, block_config=FailingStochasticStateBlockConfig()
    )
    model = cfg.build().double().eval()
    state = _episode()
    before = deepcopy(state)
    rng = torch.get_rng_state()
    with pytest.raises(ValueError, match="repeatable|deterministic"):
        model(state)
    assert torch.equal(torch.get_rng_state(), rng)
    assert model.block_model.transition_step.item() == 0
    assert model.recurrent_iteration_schedule.active_iterations == 1
    assert state.task_code is None and state.support_score is None
    torch.testing.assert_close(state.hidden, before.hidden)
    torch.testing.assert_close(state.support_inputs, before.support_inputs)
    torch.testing.assert_close(state.support_outputs, before.support_outputs)
