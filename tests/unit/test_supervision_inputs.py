"""Validate row, position and precision contracts before running invalid comparisons."""

from dataclasses import replace

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from emperor.supervision import (
    AuxiliaryTaskDiscoverySupervisionConfig,
    ClassificationConsistencySupervisionConfig,
    Comparison,
    CompressionDistillationSupervisionConfig,
    FuturePredictionSupervisionConfig,
    MaskingConfig,
    MaskingOptions,
    MaskingScopeOptions,
    NeuronCooperationSupervisionConfig,
    ReductionOptions,
    SimilarityPreservingRoutingSupervisionConfig,
    SupervisionPlan,
    TeacherConfig,
)
from emperor.supervision import (
    EmbeddingReconstructionSupervisionConfig as Embedding,
)
from emperor.supervision import (
    JacobianMatchingSupervisionConfig as Directional,
)
from emperor.supervision import (
    SupervisionLossOptions as Loss,
)
from emperor.supervision import (
    SupervisionSite as Site,
)
from tests.unit.test_supervision_engine import batch


def plan_for(encoder, term, site=Site.OUTPUT):
    return SupervisionPlan.for_model(encoder, hidden_dim=2, settings={site: [term]})


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"valid": torch.ones(2, 5)}, "boolean validity"),
        ({"support": torch.full((2, 5), float("nan"))}, "finite and nonnegative"),
        ({"support": torch.full((2, 5), -1.0)}, "finite and nonnegative"),
        ({"labels": torch.zeros(1, dtype=torch.long)}, "label"),
        ({"labels": torch.tensor(1)}, "label"),
        ({"mask_ratio": 1.1}, "ratio"),
        ({"mask_ratio": float("nan")}, "ratio"),
    ],
)
def test_invalid_batch_cannot_start_the_teacher(overrides, message):
    encoder = nn.Linear(2, 2)
    x = torch.randn(2, 5, 2)
    plan = plan_for(encoder, Embedding())
    calls = []
    with (
        encoder.register_forward_hook(lambda *args: calls.append(1)),
        pytest.raises(ValueError, match=message),
    ):
        plan(encoder, x, x, batch=replace(batch(x), **overrides))
    assert not calls and not plan.mask_step


@pytest.mark.parametrize(
    ("mask", "message"),
    [
        (None, "boolean input_mask"),
        (torch.zeros(2, 5, 3, dtype=torch.bool), "broadcast"),
    ],
)
def test_partial_teacher_needs_a_broadcastable_mask(mask, message):
    model = nn.Linear(2, 2)
    x = torch.randn(2, 5, 2)
    plan = plan_for(model, Embedding(teacher_config=TeacherConfig(mask_fraction=0.5)))
    with pytest.raises(ValueError, match=message):
        plan(model, x, x + 1, batch=replace(batch(x), input_mask=mask))


def test_alignment_cannot_assume_a_missing_or_shorter_target():
    model = nn.Linear(2, 2)
    plan = plan_for(model, Embedding())
    x = torch.randn(2, 4, 2)
    with pytest.raises(ValueError, match="unmasked input"):
        plan(model, x, batch=batch(x))
    with pytest.raises(ValueError, match="batch-first"):
        plan(model, x, x + 1, batch=batch(x[:, :3])).loss()
    target = x[:, :2]
    with pytest.raises(ValueError, match="unmasked input"):
        plan(model, x, target, batch=batch(x))


@pytest.mark.parametrize(
    "site,config,message",
    [
        (
            Site.OUTPUT,
            Embedding(mask_config=MaskingConfig(scope=MaskingScopeOptions.LOCAL)),
            "internal site",
        ),
        (Site.OUTPUT, ClassificationConsistencySupervisionConfig(), "classifier"),
        (
            Site.OUTPUT,
            NeuronCooperationSupervisionConfig(),
            "single learned sequence cluster",
        ),
        (Site.OUTPUT, CompressionDistillationSupervisionConfig(), "compressor"),
        (Site.OUTPUT, SimilarityPreservingRoutingSupervisionConfig(), "router site"),
        (Site.LINEAR, Embedding(), "named path"),
        (
            Site.LINEAR,
            AuxiliaryTaskDiscoverySupervisionConfig(path="0"),
            "complete output",
        ),
        (
            Site.LINEAR,
            FuturePredictionSupervisionConfig(path="*", target_path="1"),
            "one source",
        ),
    ],
)
def test_unavailable_site_fails_before_initializing_a_head(site, config, message):
    model = nn.Sequential(nn.Linear(2, 2), nn.Linear(2, 2))
    before = torch.random.get_rng_state()
    with pytest.raises(ValueError, match=message):
        plan_for(model, config, site)
    assert torch.equal(before, torch.random.get_rng_state())


def test_single_destination_cannot_teach_router_preferences():
    model = nn.Sequential(nn.Linear(2, 1))
    model[0].supervision_site = "ROUTER"
    model[0].num_experts = 1
    with pytest.raises(ValueError, match="two destinations"):
        plan_for(model, SimilarityPreservingRoutingSupervisionConfig(), Site.ROUTER)


def test_token_normalization_matches_manual_affine_free_layer_norm():
    x = torch.tensor([[[7.0, 8.0, 9.0], [0.0, 0.0, 0.0]]], requires_grad=True)
    y = torch.tensor([[[1.0, -2.0, 1.0], [0.0, 0.0, 0.0]]])
    observed = Embedding(loss=Loss.MSE, normalize_flag=True).build()
    scores = observed(
        Comparison(student=x, target=y, valid=batch(x).valid, weights=batch(x).support)
    )
    expected = (F.layer_norm(x, (3,)) - F.layer_norm(y, (3,))).square().mean((1, 2))
    torch.testing.assert_close(scores.values, expected)
    torch.testing.assert_close(
        torch.autograd.grad(scores.values.sum(), x)[0],
        torch.autograd.grad(expected.sum(), x)[0],
    )


def test_invalid_comparisons_reject_missing_axes_and_mismatched_devices():
    x = torch.randn(2, 4, 2)
    objective = Embedding().build()
    item = Comparison(
        student=x, target=x, valid=batch(x).valid, weights=batch(x).support
    )
    with pytest.raises(ValueError, match="batch, positions"):
        objective(replace(item, student=x[0], target=x[0]))
    with pytest.raises(ValueError, match="same device"):
        objective(replace(item, target=x.to("meta")))


@pytest.mark.parametrize(
    "mode", [MaskingOptions.TOKENS, MaskingOptions.SPAN, MaskingOptions.FEATURES]
)
def test_empty_sequence_returns_connected_zero_for_custom_masks(mode):
    x = torch.empty(2, 0, 2, requires_grad=True)
    model = nn.Linear(2, 2)
    plan = plan_for(model, Embedding(mask_config=MaskingConfig(option=mode)))
    loss = plan(model, x, x + 1, batch=batch(x)).loss()
    assert loss == 0 and next(iter(plan.coverage.values())) == 0
    loss.backward()
    assert x.grad.shape == x.shape and not model.weight.grad.count_nonzero()


def test_extra_token_masks_and_partial_references_reuse_identical_requests():
    term = Embedding(
        mask_config=MaskingConfig(option=MaskingOptions.TOKENS),
        teacher_config=TeacherConfig(mask_fraction=0.5),
    )
    model = nn.Linear(2, 2)
    plan = SupervisionPlan.for_model(
        model,
        hidden_dim=2,
        settings={Site.OUTPUT: [term, replace(term, loss=Loss.COSINE)]},
    )
    x = torch.ones(2, 40, 2)
    inputs = replace(
        batch(x), mask_ratio=0.5, input_mask=torch.zeros_like(x, dtype=torch.bool)
    )
    calls = []
    with model.register_forward_pre_hook(
        lambda module, args: calls.append(args[0].detach())
    ):
        result = plan(model, x, x + 1, batch=inputs)
    (packed,) = calls
    live, masked, partial = packed.chunk(3)
    assert (masked == 0).all(-1).sum() == 40
    assert (partial == 0).any() and ((partial == 0) <= (masked == 0)).all()
    assert torch.equal(live, x)
    result.loss().backward()


class ReuseProjection(nn.Module):
    def __init__(self):
        super().__init__()
        self.projection = nn.Linear(2, 2)

    def forward(self, x):
        return self.projection(self.projection(x))


def test_dynamically_reused_projection_checks_coefficient_count_at_execution():
    model = ReuseProjection()
    plan = plan_for(
        model,
        Embedding(
            path="projection",
            reduction=ReductionOptions.WEIGHTED_MEAN,
            event_weights=(1.0,),
        ),
        Site.LINEAR,
    )
    x = torch.randn(1, 3, 2)
    with pytest.raises(ValueError, match="reached update 2"):
        plan(model, x, x + 1, batch=batch(x)).loss()


def test_directional_matching_rejects_missing_visibility_and_rounded_activations():
    x = torch.ones(2, 3, 2)
    model = nn.Linear(2, 2)
    plan = plan_for(model, Directional())
    with pytest.raises(ValueError, match="boolean input_mask"):
        plan(model, x, x + 1, batch=batch(x))
    low = RoundToHalf()
    plan = plan_for(low, Directional())
    with pytest.raises(ValueError, match="full-precision"):
        plan(low, x, x + 1, batch=replace(batch(x), input_mask=x == 0))


class RoundToHalf(nn.Module):
    def forward(self, x):
        return x.half()


class VariableOutput(nn.Module):
    def forward(self, x):
        return x if x.eq(1.0).all() else x[:, :1]


def test_finite_difference_rejects_perturbed_sequence_changes():
    x = torch.ones(2, 3, 2)
    model = VariableOutput()
    with pytest.raises(ValueError, match="same route and shape"):
        plan_for(model, Directional())(
            model, x, x + 1, batch=replace(batch(x), input_mask=x == 0)
        )


def test_public_plan_handles_local_guidance_on_the_encoder_itself():
    class RootBlock(nn.Module):
        supervision_site = "BLOCK"

        def forward(self, x):
            return 2 * x + x.mean(1, keepdim=True)

    model = RootBlock()
    term = Embedding(
        loss=Loss.MSE,
        weight=1.0,
        mask_config=MaskingConfig(scope=MaskingScopeOptions.LOCAL, ratio=0.5),
    )
    plan = plan_for(model, term, Site.BLOCK)
    x = torch.ones(2, 4, 2, requires_grad=True)
    result = plan(model, x, batch=batch(x))
    torch.testing.assert_close(result.output, torch.full_like(x, 3))
    # Each erased position sees the mean of two preserved ones and two zeros.
    torch.testing.assert_close(result.loss(), torch.tensor(6.25))
    result.loss().backward()
    assert x.grad.count_nonzero() == 8 and next(iter(plan.coverage.values())) == 1.0


def test_task_classifier_is_required_again_on_live_readout():
    model = nn.Linear(2, 2)
    plan = SupervisionPlan.for_model(
        model,
        hidden_dim=2,
        classifier=nn.Linear(2, 4),
        num_classes=4,
        settings={Site.OUTPUT: [ClassificationConsistencySupervisionConfig()]},
    )
    x = torch.randn(2, 4, 2)
    with pytest.raises(ValueError, match="classifier"):
        plan(model, x, x + 1, batch=batch(x))
    assert not plan.mask_step


@pytest.mark.parametrize(
    "problem",
    ["batch size", "clean dtype", "clean device", "support device", "mask device"],
)
def test_input_validation_precedes_running_replays(problem):
    model = nn.Linear(2, 2)
    x = torch.randn(2, 4, 2)
    targets = replace(batch(x), input_mask=x < 0)
    y = x + 1
    if problem == "batch size":
        targets = batch(x[:1])
    elif problem == "clean dtype":
        y = y.double()
    elif problem == "clean device":
        y = y.to("meta")
    elif problem == "support device":
        x = x.to("meta")
        y = y.to("meta")
    else:
        targets = replace(targets, input_mask=targets.input_mask.to("meta"))
    term = (
        Embedding(teacher_config=TeacherConfig(mask_fraction=0.5))
        if problem == "mask device"
        else Embedding()
    )
    plan = plan_for(model, term)
    calls = []
    with (
        model.register_forward_hook(lambda *args: calls.append(1)),
        pytest.raises(ValueError, match="device|dtype|batch size"),
    ):
        plan(model, x, y, batch=targets)
    assert not calls and not plan.mask_step


def test_bypass_needs_a_restored_ancestor_of_the_compressor():
    from emperor.compression import CompressionConfig, CompressionOptions

    before = nn.Linear(2, 2)
    before.supervision_site = "BLOCK"
    compressed = CompressionConfig(
        option=CompressionOptions.SOFT_SLOT, input_dim=2, max_slots=1
    ).build()
    model = nn.Sequential(before, compressed)
    with pytest.raises(ValueError, match="restored"):
        plan_for(model, CompressionDistillationSupervisionConfig(path="0"), Site.BLOCK)


@pytest.mark.parametrize(
    "case",
    ["features", "fixed", "append", "feature_slots", "input_slots", "other_neuron"],
)
def test_bypass_and_slot_preflight_require_compatible_compression(case):
    from emperor.compression import (
        CompressionAxisOptions,
        CompressionConfig,
        CompressionOptions,
        RestorationOptions,
    )

    options = dict(option=CompressionOptions.SOFT_SLOT, input_dim=2, max_slots=1)
    if case == "fixed":
        options.update(option=CompressionOptions.TOKEN_MIXER, sequence_length=4)
    elif case == "append":
        options.update(
            restoration_option=RestorationOptions.PRESERVE_AND_APPEND, sequence_length=4
        )
    elif case in ("features", "feature_slots"):
        options.update(axis=CompressionAxisOptions.FEATURE)
    compressor = CompressionConfig(**options).build()
    model = nn.Sequential(compressor)
    term = CompressionDistillationSupervisionConfig()
    site = Site.OUTPUT
    message = "fixed-layout"
    if case == "append":
        message = "restoration"
    if case.endswith("slots"):
        term = Embedding(
            mask_config=MaskingConfig(scope=MaskingScopeOptions.LOCAL)
            if case == "feature_slots"
            else None
        )
        site = Site.SLOT
        message = "sequence compression" if case == "feature_slots" else "local mask"
    if case == "other_neuron":
        term = NeuronCooperationSupervisionConfig()
        message = "cluster"
    with pytest.raises(ValueError, match=message):
        plan_for(model, term, site)


def test_scaling_token_support_never_changes_a_weighted_mean():
    model = nn.Sequential(nn.Identity())
    x = torch.zeros(1, 2, 2, requires_grad=True)
    y = torch.tensor([[[1.0, 1.0], [2.0, 2.0]]])
    weights = torch.tensor([[1.0, 2.0]])
    plan = plan_for(model, Embedding(loss=Loss.MSE, weight=1))
    for scale in [1.0, 1e-14]:
        loss = plan(
            model, x, y, batch=replace(batch(x), support=weights * scale)
        ).loss()
        torch.testing.assert_close(loss, torch.tensor(3.0))
        torch.testing.assert_close(
            torch.autograd.grad(loss, x)[0],
            torch.tensor([[[-1 / 3, -1 / 3], [-4 / 3, -4 / 3]]]),
        )


class SequenceFirstEncoder(nn.Module):
    def forward(self, inputs, *, batch_first):
        assert not batch_first
        return inputs + inputs.mean(0, keepdim=True)


@pytest.mark.parametrize("directional", [True, False])
def test_sequence_first_input_keeps_the_original_task_layout(directional):
    model = SequenceFirstEncoder()
    tokens = torch.ones(5, 2, 2, requires_grad=True)
    mask = tokens.detach() == 0
    mask[:, 0] = True
    config = (
        Directional()
        if directional
        else Embedding(
            loss=Loss.MSE,
            weight=1.0,
            mask_config=MaskingConfig(option=MaskingOptions.TOKENS, ratio=0.4),
        )
    )
    plan = plan_for(model, config)
    aligned = replace(batch(tokens.transpose(0, 1)), input_mask=mask)
    result = plan(
        model,
        tokens,
        tokens.detach(),
        batch=aligned,
        encoder_kwargs={"batch_first": False},
    )
    torch.testing.assert_close(result.output, 2 * tokens)
    if directional:
        torch.testing.assert_close(result.loss(), torch.tensor(0.0))
        assert next(iter(plan.coverage.values())) == 0.5
    else:
        # Two of five positions are zeroed. The model adds the visible mean of 0.6.
        torch.testing.assert_close(result.loss(), torch.tensor(1.4**2))
        assert next(iter(plan.coverage.values())) == 1.0
        result.loss().backward()
        assert tokens.grad.count_nonzero() == 12


def test_a_deferred_slot_budget_still_requires_local_identity_before_binding():
    with pytest.raises(ValueError, match="local mask"):
        SupervisionPlan.validate_site(Site.SLOT, (Embedding(),), hidden_dim=2)
    term = Embedding(mask_config=MaskingConfig(scope=MaskingScopeOptions.LOCAL))
    # A reusable template can be checked before its owner supplies a slot count.
    SupervisionPlan.validate_site(Site.SLOT, (term,), hidden_dim=2)
    with pytest.raises(ValueError, match="2 unprotected slots"):
        SupervisionPlan.validate_site(Site.SLOT, (term,), hidden_dim=2, slot_budget=1)
    SupervisionPlan.validate_site(Site.SLOT, (term,), hidden_dim=2, slot_budget=2)
