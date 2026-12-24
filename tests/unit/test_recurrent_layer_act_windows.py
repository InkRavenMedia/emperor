import warnings

import pytest
import torch

from emperor.layers import (
    HierarchicalReasoningModelRecurrentConfig,
    LayerState,
    RecurrentLayerConfig,
    TinyRecursiveModelRecurrentConfig,
)
from models._recurrent_variants import RecurrentVariantOptions
from unit import test_recurrent_layer as recurrent
from unit.test_halting_stopping import act

STANDARD = RecurrentLayerConfig
TRM = TinyRecursiveModelRecurrentConfig
HRM = HierarchicalReasoningModelRecurrentConfig


def _config(variant, minimum, depth=3, **window):
    fixture = recurrent.TestRecurrentLayer()
    base = fixture.recurrent_config(
        dim=1,
        max_steps=depth,
        block_config=fixture.trainable_scale_block_config(dim=1, scale=1.1),
        **window,
    )
    base.halting_config = act(minimum, 0.999).cfg
    return RecurrentVariantOptions(
        recurrent_composition_option=variant,
        recurrent_initialization_standard_deviation=0.0,
        recurrent_answer_update_count=depth,
        recurrent_high_cycles=depth,
        recurrent_latent_updates_per_answer_update=2,
        recurrent_low_cycles=2,
    ).build_composition(base)


def _probe(model, expected_calls, *, logit=-2.0):
    projection = model.pipeline.halting.model.halting_gate_model.layers[0].model
    with torch.no_grad():
        projection.weight_params.zero_()
        projection.bias_params.fill_(logit)
    calls = []
    inputs = torch.ones(2, 1, requires_grad=True)
    with projection.register_forward_pre_hook(lambda *_: calls.append(1)):
        output = model(LayerState(inputs)).hidden
    assert len(calls) == expected_calls
    gate_grad, input_grad = torch.autograd.grad(
        output.sum(), (projection.bias_params, inputs), allow_unused=True
    )
    if not expected_calls:
        assert gate_grad is None
    elif logit < 0:
        assert gate_grad.isfinite().all() and gate_grad.abs().sum() > 0
    return input_grad


@pytest.mark.parametrize(
    "variant,depth,minimum,window,updates",
    [
        (STANDARD, 1, 1, {}, 1),
        (STANDARD, 4, 2, {"gradient_transition_count": 2}, 2),
        (STANDARD, 4, 3, {"no_gradient_transition_count": 2}, 2),
        (TRM, 3, 1, {}, 1),
        (HRM, 3, 1, {}, 1),
        (TRM, 3, 2, {"gradient_transition_count": 4}, 2),
        (HRM, 3, 2, {"no_gradient_transition_count": 5}, 2),
    ],
)
def test_act_warns_once_at_construction_for_permanent_inactivity(
    variant, depth, minimum, window, updates
):
    config = _config(variant, minimum, depth, **window)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = config.build()
        assert len(caught) == 1
        assert issubclass(caught[0].category, UserWarning)
        message = str(caught[0].message)
        assert "ACT predictor" in message
        assert f"min_steps={minimum}" in message
        assert f"reachable_updates={updates}" in message
        assert "no_gradient_transition_count" in message
        _probe(model, 0)
        _probe(model.eval(), 0)
        assert len(caught) == 1


@pytest.mark.parametrize(
    "variant,minimum,updates", [(STANDARD, 2, 4), (TRM, 1, 2), (HRM, 1, 2)]
)
def test_exact_suffix_preserves_floor_and_explains_act_alternative(
    variant, minimum, updates
):
    config = _config(variant, minimum, depth=4, gradient_transition_count=4)
    with pytest.raises(ValueError, match=f"required_update_count={updates}") as error:
        config.build()
    assert "ACT" in str(error.value)
    assert "no_gradient_transition_count" in str(error.value)


@pytest.mark.parametrize(
    "window,reason",
    [
        ({"gradient_transition_count": 0}, "greater than or equal to 1"),
        ({"gradient_transition_count": 3}, "minimum active transition count"),
        ({"no_gradient_transition_count": 2}, "less than the minimum active"),
        (
            {"gradient_transition_count": 2, "no_gradient_transition_count": 0},
            "mutually exclusive",
        ),
    ],
)
def test_invalid_windows_fail_before_act_diagnostics(window, reason):
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        with pytest.raises(ValueError, match=reason):
            _config(STANDARD, 2, initial_iterations=2, **window).build()


def test_invalid_gate_fails_before_act_diagnostic():
    config = _config(TRM, 1)
    config.halting_config.ponder_cost_weight = 0.01
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        with pytest.raises(ValueError, match="zero ponder cost"):
            config.build()


@pytest.mark.parametrize("prefix", [None, 0])
def test_fixed_four_steps_allow_two_proposals_without_an_exact_suffix(prefix):
    config = _config(STANDARD, 2, depth=4, no_gradient_transition_count=prefix)
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        assert _probe(config.build().eval(), 2) is not None


def test_exact_stick_breaking_suffix_remains_quiet():
    fixture = recurrent.TestRecurrentLayer()
    config = fixture.recurrent_config(
        dim=2,
        gradient_transition_count=2,
        halting_config=fixture.halting_config(dim=2, gate_threshold=0.0, min_steps=2),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        config.build()


@pytest.mark.parametrize("variant", [TRM, HRM])
def test_partial_cycle_prefix_counts_answers_at_transitions_six_and_nine(variant):
    config = _config(variant, 1, no_gradient_transition_count=5)
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        model = config.build().eval()
    _probe(model, 1)
    if variant is TRM:
        assert model.block_model.model.grad_modes == [False] * 5 + [True] * 4
    else:
        assert model.low_model.model.grad_modes == [False] * 4 + [True] * 2
        assert model.high_model.model.grad_modes == [False, True, True]


@pytest.mark.parametrize("variant", [TRM, HRM])
def test_hard_growth_counts_only_answers_after_the_fixed_prefix(variant):
    config = _config(
        variant,
        2,
        depth=4,
        initial_iterations=2,
        iteration_increment=2,
        no_gradient_transition_count=5,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        model = config.build()
        _probe(model, 0)
        _probe(model, 1)


@pytest.mark.parametrize("variant", [STANDARD, TRM, HRM])
@pytest.mark.parametrize("smooth", [False, True])
def test_growth_does_not_warn_for_temporary_act_warmup(variant, smooth):
    config = _config(
        variant,
        2,
        depth=4,
        initial_iterations=2,
        no_gradient_transition_count=0,
        smooth_iteration_growth_flag=smooth,
        forward_calls_before_iteration_increment=4,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        model = config.build()
        _probe(model, 0)
        model.recurrent_iteration_schedule.forward_call_progress.fill_(4)
        _probe(model, 1)
        model.recurrent_iteration_schedule.forward_call_progress.fill_(10)
        _probe(model.eval(), 2)


def test_positive_prefix_detaches_and_permits_early_exit():
    model = _config(STANDARD, 2, depth=4, no_gradient_transition_count=1).build()
    assert _probe(model, 1, logit=20.0) is None
    assert model.block_model.model.grad_modes == [False, True, True]
