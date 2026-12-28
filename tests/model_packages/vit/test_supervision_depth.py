"""Keep projection identities and separate invocations of inner loops intact."""

import pytest
import torch

from emperor.halting import AdaptiveComputationTimeConfig
from emperor.layers import (
    HierarchicalReasoningModelRecurrentConfig,
    TinyRecursiveModelRecurrentConfig,
)
from emperor.supervision import (
    EmbeddingReconstructionSupervisionConfig as Embedding,
)
from emperor.supervision import (
    FrequencyOptions,
    MaskingConfig,
    MaskingScopeOptions,
    PredictorConfig,
    PredictorOptions,
    ReductionOptions,
)
from emperor.supervision import (
    FuturePredictionSupervisionConfig as Future,
)
from emperor.supervision import (
    SupervisionLossOptions as Loss,
)
from tests.model_packages.vit.test_supervision import joint_model, labeled_pair
from tests.model_packages.vit.test_supervision_neuron import cluster

INNER = (
    "transformer.step.block_model.layers.0.model.feed_forward_layer.model.model.step"
)


def nested(term):
    return joint_model(
        recurrent_flag=True,
        recurrent_max_steps=2,
        recurrent_initial_iterations=2,
        ff_recurrent_flag=True,
        ff_recurrent_max_steps=2,
        recurrent_supervision_configs=[term],
    ).network


def test_inner_prediction_stops_before_outer_transition_resets_state():
    term = Future(
        path=INNER,
        diagnostics_flag=True,
        predictor_config=PredictorConfig(option=PredictorOptions.DIRECT),
        loss=Loss.MSE,
    )
    network = nested(term)
    observed = []
    comparisons = []
    with (
        network.encoder.get_submodule(INNER).register_forward_hook(
            lambda m, x, y: observed.append(y.hidden)
        ),
        network.supervision.objectives[0].register_forward_pre_hook(
            lambda m, x: comparisons.append(x[0])
        ),
    ):
        _, _, aux = network(labeled_pair()[0])
    assert len(observed) == 4
    assert len(comparisons) == 2
    for i, comparison in enumerate(comparisons):
        torch.testing.assert_close(comparison.student.flatten(0, 1), observed[i * 2])
        torch.testing.assert_close(comparison.target.flatten(0, 1), observed[i * 2 + 1])
    aux.backward()
    assert any(
        p.grad is not None and p.grad.abs().sum() > 0
        for p in network.encoder.get_submodule(INNER).parameters()
    )


def test_each_invocation_of_inner_recurrence_starts_with_weight_one():
    term = Embedding(
        path=INNER,
        diagnostics_flag=True,
        reduction=ReductionOptions.WEIGHTED_MEAN,
        event_weights=(1.0, 2.0),
    )
    network = nested(term)
    _, _, aux = network(labeled_pair()[0])
    assert (
        next(
            value
            for name, value in network.supervision.diagnostics.items()
            if name.endswith(".events")
        )
        == 4
    )
    assert torch.isfinite(aux)
    aux.backward()


@pytest.mark.parametrize("scope", list(MaskingScopeOptions))
@pytest.mark.parametrize("prefix", ["ff", "attn"])
def test_act_active_rows_within_flattened_projections(prefix, scope):
    controls = {
        f"{prefix}_recurrent_flag": True,
        f"{prefix}_recurrent_stack_halting_flag": True,
        f"{prefix}_recurrent_max_steps": 3,
        f"{prefix}_recurrent_halting_option": AdaptiveComputationTimeConfig,
    }
    term = Embedding(mask_config=MaskingConfig(scope=scope), diagnostics_flag=True)
    network = joint_model(**controls, recurrent_supervision_configs=[term]).network
    _, _, aux = network(labeled_pair()[0])
    assert next(iter(network.supervision.coverage.values())) == 1
    assert torch.isfinite(aux)
    aux.backward()
    assert any(
        p.grad is not None and p.grad.abs().sum() > 0
        for p in network.encoder.parameters()
    )


def test_cluster_stack_shorthand_only_selects_contextual_stacks():
    model = cluster(stack_supervision_configs=[Embedding()])
    _, _, aux = model(labeled_pair()[0])
    assert aux > 0
    assert all(".router." not in path for path in model.supervision.bindings[0].paths)
    aux.backward()


@pytest.mark.parametrize("path", ["*", "transformer.step"])
def test_custom_reasoning_memory_cannot_be_treated_as_an_ordinary_local_state(path):
    from emperor.layers import MultiRateRecurrentConfig

    term = Embedding(
        path=path, mask_config=MaskingConfig(scope=MaskingScopeOptions.LOCAL, ratio=1.0)
    )
    with pytest.raises(ValueError, match="standard, TRM or HRM"):
        joint_model(
            package="vit/expert_linear_adaptive",
            num_experts=4,
            top_k=2,
            recurrent_flag=True,
            recurrent_max_steps=2,
            recurrent_initial_iterations=2,
            recurrent_composition_option=MultiRateRecurrentConfig,
            recurrent_supervision_configs=[term],
        )


@pytest.mark.parametrize("kind", ["trm", "hrm"])
@pytest.mark.parametrize("site", ["layer", "recurrent"])
def test_joint_vit_uses_answer_one_to_predict_answer_five(kind, site):
    torch.manual_seed(173)
    settings = (
        dict(
            recurrent_composition_option=TinyRecursiveModelRecurrentConfig,
            recurrent_answer_update_count=5,
            recurrent_latent_updates_per_answer_update=2,
        )
        if kind == "trm"
        else dict(
            recurrent_composition_option=HierarchicalReasoningModelRecurrentConfig,
            recurrent_high_cycles=5,
            recurrent_low_cycles=2,
        )
    )
    term = Future(
        frequency=FrequencyOptions.SELECTED, steps=(1,), prediction_horizons=(4,)
    )
    network = joint_model(
        recurrent_flag=True,
        recurrent_initial_iterations=5,
        recurrent_no_gradient_transition_count=0,
        **settings,
        **{f"{site}_supervision_configs": [term]},
    ).network
    step = network.encoder.transformer.step
    high = step.block_model if kind == "trm" else step.high_model
    states = []
    with high.register_forward_hook(lambda _, args, out: states.append(out.hidden)):
        logits, _, auxiliary = network(labeled_pair()[0])
    # TRM alternates two latent updates with each answer. HRM uses a separate high module.
    assert len(states) == (15 if kind == "trm" else 5)
    answers = states[2::3] if kind == "trm" else states
    assert next(iter(network.supervision.coverage.values())).item() == 1
    early, late = torch.autograd.grad(
        auxiliary, (answers[0], answers[4]), allow_unused=True, retain_graph=True
    )
    assert early is not None and early.isfinite().all() and early.abs().sum() > 0
    assert late is None or torch.count_nonzero(late) == 0
    (task_gradient,) = torch.autograd.grad(logits.square().mean(), (answers[4],))
    assert task_gradient.isfinite().all() and task_gradient.abs().sum() > 0


def test_named_inner_prediction_does_not_inherit_the_outer_trm_window():
    # The outer TRM tracks only its final answer. Its FF module has a complete
    # two-step graph during that answer, so a one-step FF horizon is reachable.
    network = joint_model(
        recurrent_flag=True,
        recurrent_initial_iterations=2,
        recurrent_composition_option=TinyRecursiveModelRecurrentConfig,
        recurrent_answer_update_count=2,
        recurrent_latent_updates_per_answer_update=2,
        ff_recurrent_flag=True,
        ff_recurrent_max_steps=2,
        recurrent_supervision_configs=[Future(path=INNER)],
    ).network
    _, _, auxiliary = network(labeled_pair()[0])
    assert auxiliary.isfinite() and auxiliary.item() > 0
    auxiliary.backward()
    assert any(
        p.grad is not None and p.grad.abs().sum() > 0
        for p in network.encoder.get_submodule(INNER).parameters()
    )
