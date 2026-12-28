"""Exercise route identity and message credit through the real joint image task."""

from contextlib import ExitStack
from dataclasses import replace
from functools import partial

import pytest
import torch
from torch.nn import functional as F

from emperor.halting import AdaptiveComputationTimeConfig
from emperor.neuron import NeuronSequenceRoutingOptions
from emperor.sampler import CentroidRouterConfig
from emperor.supervision import (
    EmbeddingReconstructionSupervisionConfig,
    FrequencyOptions,
    FuturePredictionSupervisionConfig,
    MaskingConfig,
    MaskingOptions,
    MaskingScopeOptions,
    NeuronCooperationSupervisionConfig,
    PredictorConfig,
    PredictorOptions,
    ReductionOptions,
    SimilarityPreservingRoutingSupervisionConfig,
    SupervisionContext,
    SupervisionLossOptions,
    SupervisionPlan,
    SupervisionSite,
    TargetOptions,
)
from tests.model_packages.vit.expert_linear_adaptive.test_local_learning import (
    configuration as local_configuration,
)
from tests.model_packages.vit.test_supervision import joint_model, labeled_pair


def cluster(**extra):
    controls = dict(
        cluster_flag=True,
        cluster_routing_mode=NeuronSequenceRoutingOptions.LEARNED,
        cluster_x_axis_total_neurons=3,
        cluster_initial_x_axis_total_neurons=3,
        cluster_y_axis_total_neurons=1,
        cluster_initial_y_axis_total_neurons=1,
        cluster_z_axis_total_neurons=1,
        cluster_initial_z_axis_total_neurons=1,
        cluster_terminal_top_k=2,
        cluster_entry_top_k=2,
        cluster_max_steps=1,
        recurrent_flag=True,
        recurrent_initial_iterations=2,
        recurrent_max_steps=2,
        recurrent_no_gradient_transition_count=0,
    )
    return joint_model(**(controls | extra)).network


def first_visit(**kwargs):
    return EmbeddingReconstructionSupervisionConfig(
        loss=SupervisionLossOptions.MSE,
        weight=1.0,
        frequency=FrequencyOptions.SELECTED,
        steps=(1,),
        diagnostics_flag=True,
        **kwargs,
    )


def bind_neurons(encoder, term):
    return SupervisionPlan.for_model(
        encoder, hidden_dim=8, settings={SupervisionSite.NEURON: [term]}
    )


def fixed_entry(owner):
    head = owner.entry_sampler.router.model.layers[0].model
    with torch.no_grad():
        head.weight_params.zero_()
        head.bias_params.copy_(torch.tensor([1.0, 0.0, -1.0]))
    return head


def test_neuron_template_validates_terms_and_binds_one_group_across_copies():
    cfg = cluster().encoder.transformer.cfg
    before = torch.random.get_rng_state()
    with pytest.raises(TypeError, match=r"NeuronConfig.supervision_configs\[0\]"):
        replace(cfg.neuron_config, supervision_configs=[17]).build()
    assert torch.equal(torch.random.get_rng_state(), before)
    term = first_visit(reduction=ReductionOptions.WEIGHTED_MEAN, event_weights=(1.0,))
    template = replace(cfg.neuron_config, supervision_configs=[term])
    model = replace(cfg, neuron_config=template).build()
    plan = SupervisionPlan.for_model(model, hidden_dim=8)
    (binding,) = plan.bindings
    assert binding.paths == tuple(f"cluster.{name}" for name in model.cluster)
    assert plan.bindings == bind_neurons(cfg.build(), term).bindings


def test_message_guidance_requires_sequence_visits_and_task_owned_gradients():
    cfg = cluster().encoder.transformer.cfg
    with pytest.raises(ValueError, match="sequence visits"):
        bind_neurons(replace(cfg, sequence_routing_mode=None).build(), first_visit())
    local = local_configuration(feedback_option="RECONSTRUCTION")
    with pytest.raises(ValueError, match="receiver-owned local learning"):
        bind_neurons(local.experiment_config.encoder_config.build(), first_visit())


@pytest.mark.parametrize("role", ["entry", "terminal"])
def test_cooperation_rejects_non_trainable_centroid_gates(role):
    cfg = cluster().encoder.transformer.cfg
    sampler = (
        cfg.entry_sampler_config
        if role == "entry"
        else cfg.neuron_config.terminal_config.sampler_config
    )
    sampler.normalize_probabilities_flag = False
    sampler.router_config = CentroidRouterConfig(
        input_dim=sampler.router_config.input_dim,
        num_experts=sampler.num_experts,
        noisy_topk_flag=False,
    )
    with pytest.raises(ValueError, match=f"trainable {role} gates"):
        bind_neurons(cfg.build(), NeuronCooperationSupervisionConfig())


def test_cooperation_requires_one_cluster_and_one_invocation_per_view():
    model = cluster()
    owner = model.encoder.transformer
    term = NeuronCooperationSupervisionConfig()
    other = owner.cfg.build()
    with pytest.raises(ValueError, match="single learned sequence cluster"):
        bind_neurons(torch.nn.Sequential(owner, other), term)
    same_size = torch.nn.ModuleDict({"main": owner, "side": other.cluster})
    with pytest.raises(ValueError, match="complete cluster"):
        bind_neurons(same_size, replace(term, path="side.*"))
    model.encoder.transformer = torch.nn.Sequential(owner, owner)
    model.supervision = bind_neurons(model.encoder, term)
    with pytest.raises(ValueError, match="one clean cluster target"):
        model(labeled_pair()[0])
    assert SupervisionContext.current() is None


def test_different_routes_match_original_row_and_neuron_after_axons():
    torch.manual_seed(19)
    model = cluster(neuron_supervision_configs=[first_visit()])
    owner = model.encoder.transformer
    clean = torch.tensor([[0, 1], [1, 2], [0, 2], [2, 0]])
    student = torch.tensor([[2, 0], [1, 0], [0, 1], [1, 2]])
    records = {}

    def choose(_router, _args, result):
        routes = torch.cat((student, clean))
        values = result.hidden.new_tensor([3.0, 1.0]).expand_as(routes)
        return replace(
            result,
            hidden=result.hidden.new_zeros(result.hidden.shape).scatter(
                1, routes, values
            ),
        )

    def capture(_neuron, _args, result, *, index):
        # The first visit is the only one compared. Later calls may run on smaller groups.
        count = (student == index).sum().item()
        records.setdefault((True, index), result.hidden[:count])
        records.setdefault((False, index), result.hidden[count:].detach())

    images = torch.randn(4, 3, 32, 32, requires_grad=True)
    mask = model.spatial_mask(images, deterministic=True)
    with ExitStack() as stack:
        stack.enter_context(owner.entry_sampler.router.register_forward_hook(choose))
        for index, neuron in enumerate(owner.cluster.values()):
            stack.enter_context(
                neuron.register_forward_hook(
                    lambda *args, index=index: capture(*args, index=index)
                )
            )
        _, _, aux = model(images, mask=mask)

    # Reconstruct each example's intersection using only public hook outputs.
    support = F.unfold(mask.float(), 8, stride=6).mean(1)
    expected = []
    for row in range(len(student)):
        matches = set(student[row].tolist()).intersection(clean[row].tolist())
        assert len(matches) == 1
        (neuron,) = matches
        source_rows = (student == neuron).nonzero()[:, 0].tolist()
        target_rows = (clean == neuron).nonzero()[:, 0].tolist()
        source = records[True, neuron][source_rows.index(row), 1:]
        target = records[False, neuron][target_rows.index(row), 1:]
        assert source.requires_grad and not target.requires_grad
        scores = (source - target).square().mean(-1)
        expected.append((scores * support[row]).sum() / support[row].sum())
    expected = torch.stack(expected).mean()
    assert expected > 0
    torch.testing.assert_close(aux, expected)
    target_gradient = torch.autograd.grad(expected, images, retain_graph=True)[0]
    aux.backward()
    torch.testing.assert_close(images.grad, target_gradient)
    assert images.grad.abs().sum() > 0


@pytest.mark.parametrize("tied", [False, True])
def test_leave_one_out_credits_only_a_unique_helpful_message(tied):
    torch.manual_seed(13)
    term = NeuronCooperationSupervisionConfig(
        weight=1.0,
        frequency=FrequencyOptions.SELECTED,
        steps=(1,),
        diagnostics_flag=not tied,
    )
    model = cluster(
        cluster_entry_top_k=3 if tied else 2, neuron_supervision_configs=[term]
    )
    owner = model.encoder.transformer
    head = fixed_entry(owner)
    values = (1.0, 3.0, 5.0)
    if tied:
        # With equal gates, removing either helpful message raises error from 9 to 16.
        values = (1.0, 1.0, 7.0)
        with torch.no_grad():
            head.bias_params.zero_()

    def message(_neuron, _args, result, *, value):
        hidden = (
            result.hidden * 0
            + (SupervisionContext.current().rows < 2)[:, None, None] * value
        )
        return replace(result, hidden=hidden)

    with ExitStack() as stack:
        for value, neuron in zip(values, owner.cluster.values(), strict=True):
            stack.enter_context(
                neuron.register_forward_hook(partial(message, value=value))
            )
        _, _, aux = model(labeled_pair()[0])
    aux.backward()
    if tied:
        assert aux.item() == 0 and not head.bias_params.grad.any()
        assert not model.supervision.diagnostics
        assert next(iter(model.supervision.coverage.values())) == 0
        return
    torch.testing.assert_close(aux, F.softplus(torch.tensor(-1.0)))
    p = torch.sigmoid(torch.tensor(-1.0))
    torch.testing.assert_close(
        head.bias_params.grad.flatten(),
        torch.tensor([-p, p, 0.0]),
        atol=1.0e-6,
        rtol=1.0e-5,
    )
    assert head.weight_params.grad.abs().sum() > 0
    assert all(p.grad is None for p in model.decoder.parameters())


@pytest.mark.parametrize(
    ("settings", "reason"),
    [
        ({"cluster_entry_top_k": 1}, "top_k"),
        ({"cluster_beam_width": 2}, "beam"),
        (
            {
                "cluster_routing_mode": NeuronSequenceRoutingOptions.SEQUENTIAL,
                "cluster_entry_top_k": None,
            },
            "learned",
        ),
    ],
)
def test_cooperation_rejects_missing_live_mixture(settings, reason):
    with pytest.raises(ValueError, match=reason):
        cluster(
            neuron_supervision_configs=[NeuronCooperationSupervisionConfig()],
            **settings,
        )


def test_cooperation_requires_full_cluster_and_aligned_spatial_mask():
    for kwargs, error in (
        ({"path": "transformer.cluster.neuron_1_1_1"}, "cluster"),
        ({"mask_config": MaskingConfig(option=MaskingOptions.TOKENS)}, "SPATIAL"),
    ):
        with pytest.raises(ValueError, match=error):
            cluster(
                neuron_supervision_configs=[
                    NeuronCooperationSupervisionConfig(**kwargs)
                ]
            )


@pytest.mark.parametrize(
    "policy",
    [
        MaskingConfig(option=MaskingOptions.TOKENS, ratio=0.4),
        MaskingConfig(
            option=MaskingOptions.SPAN, ratio=0.4, scope=MaskingScopeOptions.LOCAL
        ),
    ],
)
def test_neuron_mask_replays_preserve_task_routes_and_counters(policy):
    settings = {"cluster_terminal_sampler_switch_loss_weight": 0.01}
    torch.manual_seed(19)
    baseline = cluster(**settings)
    torch.manual_seed(19)
    guided = cluster(
        neuron_supervision_configs=[first_visit(mask_config=policy)], **settings
    )
    for _ in range(2):
        images = labeled_pair()[0]
        mask = baseline.spatial_mask(images, deterministic=True)
        rng = torch.random.get_rng_state()
        logits, pixels, existing = baseline(images, mask=mask)
        after = torch.random.get_rng_state()
        torch.random.set_rng_state(rng)
        actual, reconstruction, aux = guided(images, mask=mask)
        assert torch.equal(torch.random.get_rng_state(), after)
        torch.testing.assert_close(actual, logits, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(reconstruction, pixels, rtol=1e-5, atol=1e-6)
        assert existing > 0 and aux > existing
        for before, current in zip(
            baseline.encoder.transformer.cluster.values(),
            guided.encoder.transformer.cluster.values(),
            strict=True,
        ):
            assert torch.equal(current.batch_counter, before.batch_counter)
        aux.backward()
        guided.zero_grad()


@pytest.mark.parametrize("step", [1, 2, 3])
def test_sequential_neuron_selected_by_its_position_in_the_chain(step):
    torch.manual_seed(31)
    model = cluster(
        cluster_routing_mode=NeuronSequenceRoutingOptions.SEQUENTIAL,
        cluster_entry_top_k=None,
        neuron_supervision_configs=[replace(first_visit(), steps=(step,))],
    )
    selected = list(model.encoder.transformer.cluster.values())[step - 1]
    observed = []
    images = labeled_pair()[0]
    mask = model.spatial_mask(images, deterministic=True)
    with selected.register_forward_hook(
        lambda _, args, result: observed.append(result.hidden)
    ):
        _, _, aux = model(images, mask=mask)
    (packed,) = observed
    source, target = packed.split([len(packed) - 2, 2])
    support = F.unfold(mask.float(), 8, stride=6).mean(1)
    expected = (source[:, 1:] - target[:, 1:]).square().mean(-1)
    torch.testing.assert_close(
        aux, ((expected * support).sum(1) / support.sum(1)).mean()
    )
    assert aux > 0 and source.requires_grad
    aux.backward()
    assert any(
        p.grad is not None and p.grad.abs().sum() > 0
        for p in selected.nucleus.parameters()
    )


def test_second_visit_excludes_rows_halted_only_in_the_student():
    torch.manual_seed(23)
    model = cluster(
        cluster_halting_flag=True,
        cluster_halting_option=AdaptiveComputationTimeConfig,
        cluster_halting_min_steps=1,
        neuron_supervision_configs=[replace(first_visit(), steps=(2,))],
    )
    owner = model.encoder.transformer
    fixed_entry(owner)
    first, _, third = owner.cluster.values()
    observed = []

    def halt(_module, _args, result):
        logits = torch.full_like(result.hidden, -20.0)
        if torch.is_grad_enabled():
            logits[1] = 20.0
        return replace(result, hidden=logits)

    def depart(_module, _args, result):
        hidden, probs, coords, loss = result
        choices = coords.new_tensor([[[3, 1, 1], [0, 0, 0]]]).expand_as(coords)
        return hidden, probs, choices, loss

    images = labeled_pair()[0]
    mask = model.spatial_mask(images, deterministic=True)
    with (
        owner.halting_model.halting_gate_model.register_forward_hook(halt),
        first.terminal.register_forward_hook(depart),
        third.register_forward_hook(
            lambda _, args, result: observed.append(result.hidden)
        ),
    ):
        _, _, aux = model(images, mask=mask)
    (packed,) = observed
    source, target = packed.split([len(packed) - 2, 2])
    assert target.size(0) == 2 and source.size(0) == 1
    support = F.unfold(mask[:1].float(), 8, stride=6).mean(1)
    score = (target[0, 1:] - source[0, 1:]).square().mean(-1)
    expected = (score * support).sum() / support.sum() / 2
    assert expected > 0
    torch.testing.assert_close(aux, expected)
    assert (
        next(
            value
            for key, value in model.supervision.diagnostics.items()
            if key.endswith(".coverage")
        )
        == 0.5
    )


def test_terminal_only_credit_requires_multiple_terminal_candidates():
    term = NeuronCooperationSupervisionConfig(
        frequency=FrequencyOptions.SELECTED, steps=(2,)
    )
    with pytest.raises(ValueError, match="visit"):
        cluster(cluster_terminal_top_k=1, neuron_supervision_configs=[term])


def test_growth_is_rejected_before_it_can_invalidate_a_site_binding():
    with pytest.raises(ValueError, match="fixed Neuron membership"):
        cluster(
            cluster_growth_threshold=3,
            cluster_x_axis_total_neurons=4,
            neuron_supervision_configs=[first_visit()],
        )


def test_failed_message_pass_restores_tracking_and_scoped_row_identity():
    torch.manual_seed(19)
    model = cluster(neuron_supervision_configs=[first_visit()])
    owner = model.encoder.transformer
    called = []

    def abort(_neuron, _args):
        if torch.is_grad_enabled():
            called.append(True)
            raise RuntimeError("forced Neuron failure")

    with ExitStack() as stack:
        for neuron in owner.cluster.values():
            stack.enter_context(neuron.register_forward_pre_hook(abort))
        with pytest.raises(RuntimeError, match="forced Neuron"):
            model(labeled_pair()[0])
    assert len(called) == 1
    assert SupervisionContext.current() is None
    assert all(
        not n._forward_hooks and not n._forward_pre_hooks
        for n in owner.cluster.values()
    )
    _, _, aux = model(labeled_pair()[0])
    assert aux.isfinite() and aux > 0
    aux.backward()


@pytest.mark.parametrize(
    "term",
    [
        FuturePredictionSupervisionConfig(prediction_horizons=(2,)),
        FuturePredictionSupervisionConfig(prediction_horizons=(1, 3)),
        replace(first_visit(), steps=(1, 3)),
        first_visit(reduction=ReductionOptions.WEIGHTED_MEAN, event_weights=(0.0, 1.0)),
        FuturePredictionSupervisionConfig(
            frequency=FrequencyOptions.SELECTED, steps=(2,)
        ),
        FuturePredictionSupervisionConfig(
            target=TargetOptions.WEIGHTED_FUTURE,
            prediction_horizons=(1, 3),
            future_weights=(0.0, 1.0),
        ),
        FuturePredictionSupervisionConfig(
            path="transformer.cluster.neuron_1_1_1",
            target_path="transformer.cluster.neuron_2_1_1",
        ),
        EmbeddingReconstructionSupervisionConfig(
            frequency=FrequencyOptions.SELECTED, steps=(3,)
        ),
        EmbeddingReconstructionSupervisionConfig(
            frequency=FrequencyOptions.INTERVAL, interval=3
        ),
        EmbeddingReconstructionSupervisionConfig(
            reduction=ReductionOptions.WEIGHTED_MEAN, event_weights=(1.0,)
        ),
        NeuronCooperationSupervisionConfig(
            frequency=FrequencyOptions.SELECTED, steps=(3,)
        ),
    ],
)
def test_preflight_rejects_impossible_neuron_windows(term):
    with pytest.raises(ValueError, match="visit"):
        cluster(neuron_supervision_configs=[term])


@pytest.mark.parametrize(
    "term",
    [
        FuturePredictionSupervisionConfig(),
        replace(first_visit(), path="transformer.cluster.neuron_3_1_1"),
    ],
)
def test_preflight_rejects_sequential_selection_without_matching_visit(term):
    with pytest.raises(ValueError, match="visit"):
        cluster(
            cluster_routing_mode=NeuronSequenceRoutingOptions.SEQUENTIAL,
            cluster_entry_top_k=None,
            neuron_supervision_configs=[term],
        )


@pytest.mark.parametrize(
    "future",
    [
        {},
        dict(
            target=TargetOptions.WEIGHTED_FUTURE,
            prediction_horizons=(1, 3),
            future_weights=(1.0, 0.0),
        ),
    ],
)
def test_later_message_taught_only_on_a_matched_repeat_visit(future):
    torch.manual_seed(29)
    term = FuturePredictionSupervisionConfig(
        loss=SupervisionLossOptions.MSE,
        weight=1.0,
        predictor_config=PredictorConfig(option=PredictorOptions.DIRECT),
        diagnostics_flag=True,
        **future,
    )
    model = cluster(neuron_supervision_configs=[term])
    owner = model.encoder.transformer
    fixed_entry(owner)
    first, _, _ = owner.cluster.values()
    messages = []

    def depart(_module, _args, result):
        hidden, probs, coords, loss = result
        # First row revisits Neuron 1. Second row only reaches Neuron 3.
        choices = coords.new_tensor([[[1, 1, 1], [3, 1, 1]], [[3, 1, 1], [0, 0, 0]]])
        return hidden, probs, choices, loss

    images = labeled_pair()[0]
    mask = model.spatial_mask(images, deterministic=True)
    with (
        first.terminal.register_forward_hook(depart),
        first.register_forward_hook(
            lambda _, args, result: messages.append(result.hidden)
        ),
    ):
        logits, _, aux = model(images, mask=mask)
    early, later = messages
    support = F.unfold(mask[:1].float(), 8, stride=6).mean(1)
    score = (later[0, 1:].detach() - early[0, 1:]).square().mean(-1)
    expected = (score * support).sum() / support.sum() / 2
    assert expected > 0
    torch.testing.assert_close(aux, expected)
    actual, teacher = torch.autograd.grad(
        aux, (early, later), retain_graph=True, allow_unused=True
    )
    exact = torch.autograd.grad(expected, early, retain_graph=True)[0]
    torch.testing.assert_close(actual, exact)
    assert teacher is None
    assert actual[1].eq(0).all()
    assert torch.autograd.grad(logits.square().sum(), later)[0].abs().sum() > 0


@pytest.mark.parametrize("cooperation", [False, True])
@pytest.mark.parametrize("frequency", [FrequencyOptions.EVERY, FrequencyOptions.LAST])
def test_latest_visit_reduces_simultaneous_branches_per_row(cooperation, frequency):
    torch.manual_seed(7)
    reduction = (
        ReductionOptions.LAST
        if frequency is FrequencyOptions.EVERY
        else ReductionOptions.MEAN
    )
    if cooperation:
        term = NeuronCooperationSupervisionConfig(
            weight=1.0,
            frequency=frequency,
            reduction=reduction,
            diagnostics_flag=True,
        )
    else:
        term = EmbeddingReconstructionSupervisionConfig(
            loss=SupervisionLossOptions.MSE,
            weight=1.0,
            frequency=frequency,
            reduction=reduction,
        )
    model = cluster(neuron_supervision_configs=[term])
    owner = model.encoder.transformer
    entry = fixed_entry(owner)
    first, _, _ = owner.cluster.values()
    terminal = first.terminal.sampler.router.model.layers[0].model
    with torch.no_grad():
        terminal.weight_params.zero_()
        terminal.bias_params.fill_(-8.0)
        terminal.bias_params.reshape(-1)[:2] = torch.tensor([1.0, 0.0])

    def depart(_module, _args, result):
        hidden, probs, coords, loss = result
        # Row 0 has messages from Neurons 1 and 3. Row 1 has escaped.
        choices = coords.new_tensor([[[1, 1, 1], [3, 1, 1]], [[0, 0, 0], [0, 0, 0]]])
        return hidden, probs, choices.repeat(2, 1, 1), loss

    def constant(_neuron, _args, result, *, value):
        return replace(
            result,
            hidden=result.hidden * 0
            + (SupervisionContext.current().rows < 2)[:, None, None] * value,
        )

    calls = []
    with ExitStack() as stack:
        stack.enter_context(
            model.encoder.register_forward_pre_hook(
                lambda m, a: calls.append(a[0].shape[0])
            )
        )
        stack.enter_context(
            owner.register_forward_pre_hook(
                lambda m, a: calls.append(a[0].hidden.size(0))
            )
        )
        stack.enter_context(first.terminal.register_forward_hook(depart))
        for index, neuron in enumerate(owner.cluster.values()):
            stack.enter_context(
                neuron.register_forward_hook(
                    lambda *args, value=2 * index + 1: constant(*args, value=value)
                )
            )
        _, _, aux = model(labeled_pair()[0])
    assert calls == [4, 4]
    if not cooperation:
        # Row 0 contributes (1²+5²)/2 from visit 2. Row 1 contributes (1²+3²)/2
        # from visit 1, the last time it produced a message.
        torch.testing.assert_close(aux, torch.tensor(9.0))
        return
    torch.testing.assert_close(aux, F.softplus(torch.tensor(-1.0)))
    aux.backward()
    assert entry.bias_params.grad.abs().sum() > 0
    p = torch.sigmoid(torch.tensor(-1.0)) / 2
    grad = terminal.bias_params.grad.flatten()
    torch.testing.assert_close(
        grad[:2], torch.tensor([-p, p]), atol=1.0e-6, rtol=1.0e-5
    )
    assert (
        next(
            value
            for key, value in model.supervision.diagnostics.items()
            if key.endswith(".coverage")
        )
        == 1.0
    )


def test_cluster_entry_routes_are_not_token_routers():
    with pytest.raises(ValueError, match="token"):
        cluster(
            router_supervision_configs=[
                SimilarityPreservingRoutingSupervisionConfig(
                    path="transformer.entry_sampler.router"
                )
            ]
        )


def test_a_second_visit_is_not_a_second_update_within_one_layer_stream():
    with pytest.raises(ValueError, match="one update"):
        cluster(
            recurrent_flag=False,
            layer_supervision_configs=[FuturePredictionSupervisionConfig()],
        )
