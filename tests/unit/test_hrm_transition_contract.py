"""Architecture-independent construction and execution at both HRM boundaries."""

from copy import deepcopy
from dataclasses import dataclass, field, replace

import pytest
import torch

from emperor._validation import RecurrentSlotLayout
from emperor.attention import AttentionLayerState
from emperor.config import ConfigBase
from emperor.halting import AdaptiveComputationTimeConfig, HaltingHiddenStateModeOptions
from emperor.layers import (
    AttentionResidualConfig,
    HierarchicalReasoningModelRecurrentConfig,
    LayerNormPositionOptions,
    LayerState,
    NormalizationOptions,
)
from emperor.nn import ForwardSchedule, ForwardScheduleCounterOptions, Module
from emperor.transformer import (
    TransformerDecoderLayerState,
    TransformerEncoderLayerState,
)
from support.recurrent import FailingStochasticStateBlockConfig, RecordingBlockConfig
from unit.test_transformer import encoder_stack, linear_stack


def hrm(dim=2, **changes):
    return replace(
        HierarchicalReasoningModelRecurrentConfig(
            input_dim=dim,
            output_dim=dim,
            high_cycles=3,
            low_cycles=2,
            initial_iterations=2,
            iteration_increment=1,
            forward_calls_before_iteration_increment=4,
            initialization_standard_deviation=0.0,
            recurrent_normalization=NormalizationOptions.LAYER_NORM,
            recurrent_layer_norm_position=LayerNormPositionOptions.DISABLED,
            high_block_config=RecordingBlockConfig(),
            low_block_config=RecordingBlockConfig(),
        ),
        **changes,
    )


@dataclass
class ScaleConfig(ConfigBase):
    input_dim: int | None = None
    output_dim: int | None = None
    factor: float = 1.0
    active: bool = True
    nested: RecordingBlockConfig = field(default_factory=RecordingBlockConfig)

    def _registry_owner(self):
        return Scale


@dataclass(kw_only=True)
class RequiredScaleConfig(ScaleConfig):
    label: str


class Scale(Module):
    def __init__(self, cfg, overrides=None):
        super().__init__()
        self.cfg = self._override_config(cfg, overrides)
        self.factor = torch.nn.Parameter(torch.tensor(self.cfg.factor))
        self.register_buffer("calls", torch.tensor(0))

    def forward(self, state):
        self.calls.add_(1)
        return replace(state, hidden=state.hidden * self.factor)


@pytest.mark.parametrize("required", [False, True])
def test_dimension_binding_keeps_explicit_defaults_and_required_fields(required):
    source = RequiredScaleConfig(label="scale") if required else ScaleConfig()
    high = replace(source, factor=9.0, nested=RecordingBlockConfig(input_dim=5))
    low = replace(source, factor=3.0, active=False)
    cfg = hrm(high_block_config=high, low_block_config=low)
    saved = deepcopy(cfg)
    first, second = cfg.build(), cfg.build()
    for model in (first, second):
        assert model.high_model.cfg.factor == 9
        assert model.low_model.cfg.factor == 3
        assert model.low_model.cfg.active is False
        assert model.high_model.cfg.nested.input_dim == 5
        assert model.low_model.cfg.input_dim == model.high_model.cfg.output_dim == 2
        if required:
            assert model.low_model.cfg.label == "scale"
    first.high_model.cfg.nested.input_dim = 7
    assert second.high_model.cfg.nested.input_dim == 5
    assert cfg == saved
    zero = replace(high, factor=0.0)
    same = hrm(high_block_config=zero, low_block_config=zero).build()
    assert same.high_model.cfg.factor == same.low_model.cfg.factor == 0
    assert same.high_model.cfg.nested is not same.low_model.cfg.nested
    assert same.high_model.calls.data_ptr() != same.low_model.calls.data_ptr()
    assert same.high_model.factor.data_ptr() != same.low_model.factor.data_ptr()


@pytest.mark.parametrize("shared", ["module", "weight", "buffer"])
def test_custom_factory_cannot_silently_tie_roles(monkeypatch, shared):
    singleton = ScaleConfig().build()

    def build(cfg, overrides=None):
        if shared == "module":
            return singleton
        block = Scale(cfg, overrides)
        if shared == "weight":
            block.factor = torch.nn.Parameter(singleton.factor.detach())
        else:
            block.calls = singleton.calls.view_as(singleton.calls)
        return block

    monkeypatch.setattr(ScaleConfig, "build", build)
    template = ScaleConfig()
    with pytest.raises(
        ValueError, match="high_block_config.*low_block_config.*independent"
    ):
        hrm(high_block_config=template, low_block_config=template).build()


@pytest.mark.parametrize("role", ["high", "low"])
@pytest.mark.parametrize("name", ["key_padding_mask", "encoder_output"])
@pytest.mark.parametrize("resize", [False, True])
def test_failed_context_write_restores_caller(role, name, resize):
    model = hrm().build()
    x = torch.ones(1, 2, 2)
    if name == "key_padding_mask":
        borrowed = torch.tensor([[False, True]])
        state = AttentionLayerState(x, key_padding_mask=borrowed)
    else:
        borrowed = torch.ones_like(x)
        state = TransformerDecoderLayerState(x, encoder_output=borrowed)
    saved = borrowed.clone()

    def clear_context(block, args, output):
        tensor = getattr(output, name)
        if resize:
            tensor.resize_(0)
        else:
            tensor.zero_()

    with getattr(model, f"{role}_model").register_forward_hook(clear_context):
        with pytest.raises(ValueError, match=f"{role}_block_config.*{name}"):
            model(state)
    assert getattr(state, name) is borrowed and torch.equal(borrowed, saved)


@pytest.mark.parametrize("batch_first", [False, True])
def test_mixed_sequence_axes_rejected_and_matching_axes_isolate_samples(batch_first):
    torch.manual_seed(4)
    high = encoder_stack(8, num_layers=1)
    low = deepcopy(high)
    high.layer_config.layer_model_config.attention_config.batch_first_flag = batch_first
    low.layer_config.layer_model_config.attention_config.batch_first_flag = (
        not batch_first
    )
    cfg = hrm(8, high_block_config=high, low_block_config=low)
    before = torch.get_rng_state()
    with pytest.raises(
        ValueError, match="high_block_config.*low_block_config.*batch_first"
    ):
        cfg.build()
    assert torch.equal(before, torch.get_rng_state())
    low.layer_config.layer_model_config.attention_config.batch_first_flag = batch_first
    model = cfg.build().eval()
    x = torch.randn(2, 2, 8)
    y = x.clone()
    y[1] = torch.randn_like(y[1])

    def run(inputs):
        data = inputs if batch_first else inputs.transpose(0, 1)
        result = model(TransformerEncoderLayerState(data))
        return result.hidden if batch_first else result.hidden.transpose(0, 1)

    original, changed = run(x), run(y)
    torch.testing.assert_close(original[0], changed[0], rtol=0, atol=0)
    assert not torch.equal(original[1], changed[1])


@pytest.mark.parametrize("role", ["high", "low"])
def test_deferred_role_cannot_conflict_with_declared_batch_axis(role):
    torch.manual_seed(4)
    declared = encoder_stack(8, num_layers=1)
    declared.layer_config.layer_model_config.attention_config.batch_first_flag = True
    deferred = deepcopy(declared)
    deferred.layer_config.layer_model_config.attention_config.batch_first_flag = None
    model = (
        hrm(
            8,
            high_block_config=declared if role == "high" else deferred,
            low_block_config=declared if role == "low" else deferred,
        )
        .build()
        .eval()
    )
    x = torch.randn(2, 2, 8)
    with RecurrentSlotLayout.bind(2, batch_first=False):
        with pytest.raises(ValueError, match=f"{role}_block_config.*batch_first_flag"):
            model(TransformerEncoderLayerState(x))
    assert model.recurrent_iteration_schedule.forward_call_progress == 0
    y = x.clone()
    y[1] = torch.randn_like(y[1])
    with RecurrentSlotLayout.bind(2, batch_first=True):
        first = model(TransformerEncoderLayerState(x)).hidden
        second = model(TransformerEncoderLayerState(y)).hidden
    torch.testing.assert_close(first[0], second[0], rtol=0, atol=0)


def test_sequence_first_attention_aligns_act_to_the_batch_first_padding_mask():
    torch.manual_seed(4)
    template = encoder_stack(8, num_layers=1)
    template.layer_config.layer_model_config.attention_config.batch_first_flag = False
    model = hrm(
        8,
        high_block_config=template,
        low_block_config=template,
        no_gradient_transition_count=0,
        halting_config=AdaptiveComputationTimeConfig(
            input_dim=8,
            halting_gate_config=linear_stack(8, 1),
            threshold=0.999,
            min_steps=1,
            ponder_cost_weight=0.0,
            hidden_state_mode=HaltingHiddenStateModeOptions.RAW,
        ),
    ).build()
    padding = torch.tensor([[False, True], [False, False]])
    scores = []
    answers = []

    def score(hidden):
        scores.append(hidden)
        return hidden.new_zeros(hidden.size(0))

    def observe(block, args, output):
        answers.append(output.hidden)

    model.pipeline.halting.model.score = score
    with model.high_model.register_forward_hook(observe):
        model(
            TransformerEncoderLayerState(torch.randn(2, 2, 8), key_padding_mask=padding)
        )
    torch.testing.assert_close(scores[0], answers[0][~padding.T])


@pytest.mark.parametrize("role", ["high", "low"])
@pytest.mark.parametrize("progress", [0, 4])
@pytest.mark.parametrize(
    "damage", ["state", "padding", "attention", "context", "shape", "dtype"]
)
def test_transition_error_names_role_and_preserves_caller(role, progress, damage):
    model = hrm(
        smooth_iteration_growth_flag=True, no_gradient_transition_count=0
    ).build()
    model.recurrent_iteration_schedule.forward_call_progress.fill_(progress)
    x = torch.ones(1, 2, 2)
    loss = torch.tensor(42.0)
    padding = torch.tensor([[False, True]])
    mask = torch.zeros(2, 2)
    memory = torch.randn_like(x)
    state = (
        TransformerDecoderLayerState(x, loss=loss, encoder_output=memory)
        if damage == "context"
        else AttentionLayerState(
            x, loss=loss, key_padding_mask=padding, attention_mask=mask
        )
    )

    def corrupt(block, args, result):
        if damage == "state":
            return LayerState(result.hidden)
        if damage == "padding":
            result.key_padding_mask = None
        elif damage == "attention":
            result.attention_mask = torch.ones_like(mask)
        elif damage == "context":
            result.encoder_output = None
        elif damage == "shape":
            result.hidden = result.hidden[:, :1]
        else:
            result.hidden = result.hidden.double()
        return result

    with getattr(model, f"{role}_model").register_forward_hook(corrupt):
        with pytest.raises((ValueError, TypeError), match=f"{role}_block_config"):
            model(state)
    assert state.hidden is x and state.loss is loss
    if damage == "context":
        assert state.encoder_output is memory
    else:
        assert state.key_padding_mask is padding and state.attention_mask is mask
    assert model.recurrent_iteration_schedule.forward_call_progress == progress


@pytest.mark.parametrize("progress", [0, 4])
def test_failed_forward_restores_caller_counters_and_rng(progress):
    cfg = hrm(
        high_block_config=FailingStochasticStateBlockConfig(fail_on_transition_step=2),
        low_block_config=ScaleConfig(),
        no_gradient_transition_count=0,
        smooth_iteration_growth_flag=True,
    )
    model = cfg.build()
    model.recurrent_iteration_schedule.forward_call_progress.fill_(progress)
    original = deepcopy(model.state_dict())
    x, loss = torch.ones(1, 2), torch.tensor(42.0)
    state = TransformerEncoderLayerState(x, loss=loss)
    before = torch.get_rng_state()
    with pytest.raises(RuntimeError, match="target transition failed"):
        model(state)
    assert state.hidden is x and state.loss is loss
    torch.testing.assert_close(model.state_dict(), original, atol=0, rtol=0)
    assert torch.equal(before, torch.get_rng_state())


@pytest.mark.parametrize("fail", [False, True])
def test_grouped_forward_commits_only_successful_pending_counters(fail):
    model = hrm().build()
    block = model.low_model
    schedule = ForwardSchedule(block)
    warmup = ForwardScheduleCounterOptions.WARMUP_STEP
    decay = ForwardScheduleCounterOptions.DECAY_STEP
    for counter in (warmup, decay):
        block.register_buffer(counter.value, torch.tensor(0))

    def update_counters(module, args, result):
        schedule.set_value(warmup, 20)
        schedule.set_run_value(decay, 30)
        if fail:
            raise RuntimeError("transition failed")

    with (
        ForwardSchedule.grouped_calls() as group,
        group(),
        ForwardSchedule.once_per_recurrent_run(),
        block.register_forward_hook(update_counters),
    ):
        schedule.set_value(warmup, 3)
        schedule.set_run_value(decay, 4)
        state = LayerState(torch.ones(1, 2))
        if fail:
            with pytest.raises(RuntimeError, match="transition failed"):
                model(state)
        else:
            model(state)
    assert schedule.value(warmup) == (3 if fail else 20)
    assert schedule.value(decay) == (4 if fail else 30)
    assert model.recurrent_iteration_schedule.forward_call_progress == int(not fail)


def test_provisional_branch_does_not_invalidate_saved_buffer():
    model = hrm(
        high_block_config=ScaleConfig(),
        gradient_transition_count=2,
        smooth_iteration_growth_flag=True,
    ).build()
    model.recurrent_iteration_schedule.forward_call_progress.fill_(4)

    def scale_by_call(block, args, output):
        return replace(output, hidden=output.hidden * block.calls)

    with model.high_model.register_forward_hook(scale_by_call):
        result = model(LayerState(torch.ones(1, 2, requires_grad=True)))
    result.hidden.sum().backward()
    assert model.high_model.factor.grad.norm() > 0
    assert model.high_model.calls == 3


def test_untracked_auxiliary_parameter_does_not_leak_through_prefix():
    model = hrm(high_block_config=ScaleConfig(), low_block_config=ScaleConfig()).build()

    def auxiliary(block, args, output):
        return replace(output, loss=block.factor)

    with (
        model.high_model.register_forward_hook(auxiliary),
        model.low_model.register_forward_hook(auxiliary),
    ):
        result = model(LayerState(torch.ones(1, 2)))
    assert result.loss.item() == 6
    result.loss.backward()
    assert (
        model.high_model.factor.grad.item() == model.low_model.factor.grad.item() == 1
    )


@dataclass
class MatrixConfig(ConfigBase):
    role: str
    input_dim: int | None = None
    output_dim: int | None = None

    def _registry_owner(self):
        return MatrixBlock


class MatrixBlock(Module):
    def __init__(self, cfg, overrides=None):
        super().__init__()
        self.cfg = self._override_config(cfg, overrides)
        matrix = torch.tensor([[1.0, 1.0], [0.0, 1.0]])
        self.weight = torch.nn.Parameter(matrix if self.cfg.role == "L" else matrix.T)

    def forward(self, state):
        out = state.hidden @ self.weight
        return replace(state, hidden=out, loss=out.sum())


def matrix_hrm(**settings):
    cfg = hrm(
        high_block_config=MatrixConfig("H"),
        low_block_config=MatrixConfig("L"),
        **settings,
    )
    model = cfg.build().double()
    model.low_initial.copy_(torch.tensor([1.0, -1.0]))
    model.high_initial.copy_(torch.tensor([0.0, 1.0]))
    return model


def independent_reference(x, low_weight, high_weight, low_count, high_count, full):
    low = x.new_tensor([[1, -1]])
    high = x.new_tensor([[0, 1]])
    trace = []
    losses = []
    for i in range(high_count):
        for j in range(low_count):
            low_input = low + high + x
            low = low_input @ low_weight
            tracked = full or (i == high_count - 1 and j == low_count - 1)
            if not tracked:
                low = low.detach()
            trace.append(("L", low_input.tolist(), low.tolist(), tracked))
            losses.append(low.sum())
        high_input = high + low
        high = high_input @ high_weight
        tracked = full or i == high_count - 1
        if not tracked:
            high = high.detach()
        trace.append(("H", high_input.tolist(), high.tolist(), tracked))
        losses.append(high.sum())
    return high, 7 + sum(losses), trace


@pytest.mark.parametrize("low, high", [(2, 2), (1, 1), (3, 1), (1, 3), (3, 2), (2, 3)])
@pytest.mark.parametrize("full", [False, True])
def test_noncommuting_clocks_match_values_calls_and_gradients(low, high, full):
    model = matrix_hrm(
        low_cycles=low,
        high_cycles=high,
        initial_iterations=high,
        no_gradient_transition_count=0 if full else None,
    )
    trace = []

    def observe(block, args, output):
        trace.append(
            (
                block.cfg.role,
                args[0].hidden.tolist(),
                output.hidden.tolist(),
                torch.is_grad_enabled(),
            )
        )

    x = torch.tensor([[1.0, 2.0]], dtype=torch.float64, requires_grad=True)
    parameters = (x, model.low_model.weight, model.high_model.weight)
    with (
        model.low_model.register_forward_hook(observe),
        model.high_model.register_forward_hook(observe),
    ):
        output = model(LayerState(x, loss=x.new_tensor(7.0)))
    clones = [p.detach().clone().requires_grad_() for p in parameters]
    answer, loss, expected = independent_reference(*clones, low, high, full)
    assert trace == expected
    torch.testing.assert_close(
        (output.hidden, output.loss), (answer, loss), rtol=0, atol=0
    )
    for include_loss in (False, True):
        actual = torch.autograd.grad(
            output.hidden.sum() + include_loss * output.loss,
            parameters,
            retain_graph=True,
        )
        reference = torch.autograd.grad(
            answer.sum() + include_loss * loss, clones, retain_graph=True
        )
        torch.testing.assert_close(actual, reference, rtol=0, atol=0)
        if (low, high) == (2, 2) and not include_loss:
            assert output.hidden.tolist() == [[145, 98]]
            assert output.loss.item() == 473
            assert actual[0].tolist() == ([[87, 38]] if full else [[3, 2]])


@pytest.mark.parametrize(
    "progress, depth, weight",
    [
        (0, 2, 0),
        (19_999, 2, 0),
        (20_000, 3, 0.0001),
        (24_999, 3, 0.5),
        (29_999, 3, 1.0),
        (30_000, 3, 0),
        (159_999, 9, 0),
        (160_000, 10, 0.0001),
        (169_999, 10, 1.0),
        (170_000, 10, 0),
    ],
)
def test_nested_growth_boundary_counts_and_strict_resume(progress, depth, weight):
    settings = dict(
        high_cycles=10,
        forward_calls_before_iteration_increment=20_000,
        smooth_iteration_growth_flag=True,
        no_gradient_transition_count=0,
    )
    model = matrix_hrm(**settings)
    model.recurrent_iteration_schedule.record_successful_forward(progress)
    snapshot = model.recurrent_iteration_schedule.snapshot()
    assert (snapshot.active_iterations, snapshot.transition_weight) == (depth, weight)
    restored = matrix_hrm(**settings)
    restored.load_state_dict(deepcopy(model.state_dict()), strict=True)
    x = torch.tensor([[1.0, 2.0]], requires_grad=True, dtype=torch.float64)
    calls = []

    def record(block, args):
        calls.append(block.cfg.role)

    with (
        model.high_model.register_forward_pre_hook(record),
        model.low_model.register_forward_pre_hook(record),
    ):
        output = model(LayerState(x, loss=x.new_tensor(7.0)))
    assert "".join(calls) == "LLH" * depth
    result = restored(LayerState(x, loss=x.new_tensor(7.0)))
    torch.testing.assert_close(
        (output.hidden, output.loss), (result.hidden, result.loss), atol=0, rtol=0
    )
    torch.testing.assert_close(
        model.state_dict(), restored.state_dict(), atol=0, rtol=0
    )
    params = (x, model.low_model.weight, model.high_model.weight)
    answer, loss, _ = independent_reference(*params, 2, depth, True)
    if weight:
        shorter, smaller_loss, _ = independent_reference(*params, 2, depth - 1, True)
        answer = (1 - weight) * shorter + weight * answer
        loss = (1 - weight) * smaller_loss + weight * loss
    torch.testing.assert_close((output.hidden, output.loss), (answer, loss))
    actual = torch.autograd.grad(output.hidden.sum() + output.loss, params)
    expected = torch.autograd.grad(answer.sum() + loss, params)
    resumed = torch.autograd.grad(
        result.hidden.sum() + result.loss,
        (x, restored.low_model.weight, restored.high_model.weight),
    )
    torch.testing.assert_close(actual, resumed, atol=0, rtol=0)
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("additive", [False, True])
def test_mixed_act_tracks_only_live_positions_and_high_history(additive):
    model = matrix_hrm(
        high_cycles=4,
        initial_iterations=4,
        no_gradient_transition_count=0,
        halting_config=AdaptiveComputationTimeConfig(
            input_dim=2,
            halting_gate_config=linear_stack(2, 1),
            threshold=0.999,
            min_steps=2,
            ponder_cost_weight=0.0,
            hidden_state_mode=HaltingHiddenStateModeOptions.RAW,
        ),
        residual_config=AttentionResidualConfig(block_size=1, rms_norm_epsilon=1e-6),
    )
    gate_rows = []
    history = []
    high_outputs = []

    def score(hidden):
        gate_rows.append(hidden.size(0))
        return hidden.new_tensor([20.0, 0.0] if len(gate_rows) == 1 else [0.0])

    def observe(step, args, state):
        if state.transition_index % 3 == 0:
            history.append(state.residual_state.sources)

    def collect(block, args, output):
        high_outputs.append(output.hidden)

    model.pipeline.halting.model.score = score
    padding = torch.tensor([[False, False, True]])
    if additive:
        padding = torch.zeros_like(padding, dtype=torch.float64).masked_fill(
            padding, -torch.inf
        )
    x = torch.tensor(
        [[[1.0, 2.0], [2.0, 1.0], [5.0, 7.0]]], dtype=torch.float64, requires_grad=True
    )
    with (
        model.step.register_forward_hook(observe),
        model.high_model.register_forward_hook(collect),
    ):
        for training in (True, False):
            gate_rows.clear()
            history.clear()
            high_outputs.clear()
            model.train(training)
            output = model(AttentionLayerState(x, key_padding_mask=padding))
            assert gate_rows == [2, 1]
            assert [len(entries) for entries in history] == [2, 3, 4]
            for entries in history:
                torch.testing.assert_close(
                    entries[1:], tuple(high_outputs[: len(entries) - 1])
                )
            first, second, third = [torch.stack(items).mean(0) for items in history]
            expected = torch.stack(
                (second[0, 0], (second[0, 1] + third[0, 1]) / 2, first[0, 2])
            )[None]
            torch.testing.assert_close(output.hidden, expected)
            assert output.key_padding_mask is padding
            gradient = torch.autograd.grad(output.hidden[:, :2].sum(), x)[0]
            assert gradient[:, 2].count_nonzero() == 0
