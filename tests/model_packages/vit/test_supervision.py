"""Exercise training-only guidance through the real joint ViT task."""

from dataclasses import replace

import pytest
import torch
from torch.nn import functional as F

from emperor.compression import CompressionOptions
from emperor.supervision import (
    AuxiliaryTaskDiscoverySupervisionConfig,
    ClassificationConsistencySupervisionConfig,
    CompressionDistillationSupervisionConfig,
    DifficultyPredictionSupervisionConfig,
    EmbeddingReconstructionSupervisionConfig,
    FrequencyOptions,
    FuturePredictionSupervisionConfig,
    JacobianMatchingSupervisionConfig,
    MaskingConfig,
    MaskingOptions,
    MaskingScopeOptions,
    PredictorConfig,
    PredictorOptions,
    ReductionOptions,
    RelationalDistillationSupervisionConfig,
    RelationOptions,
    SimilarityPreservingRoutingSupervisionConfig,
    SupervisionContext,
    SupervisionLossOptions,
    TargetOptions,
    TeacherConfig,
    TeacherOptions,
)
from models.catalog import model_package
from tests.model_packages.vit.test_classification_reconstruction import ENCODER, TASK


def joint_model(*terms, package="vit/linear", **overrides):
    owner = model_package(package)
    config = owner.build_configuration(
        experiment_task=TASK, config_overrides=ENCODER | overrides
    )
    if terms:
        config = replace(config, supervision_configs=terms)
    return owner.build_model(config)


def test_embedding_distance_reaches_encoder_and_preserves_task():
    torch.manual_seed(7)
    baseline = joint_model()
    torch.manual_seed(7)
    guided = joint_model(
        EmbeddingReconstructionSupervisionConfig(
            loss=SupervisionLossOptions.MSE, weight=0.25
        )
    )
    assert guided.load_state_dict(baseline.state_dict(), strict=False).missing_keys == [
        "network.supervision._extra_state"
    ]
    images = torch.randn(2, 3, 32, 32)
    network = guided.network
    mask = network.spatial_mask(images, deterministic=True)
    initial = torch.random.get_rng_state()
    logits, decoded, original = baseline.network(images, mask=mask)
    after = torch.random.get_rng_state()
    torch.random.set_rng_state(initial)
    scores, pixels, aux = network(images, mask=mask)
    assert torch.equal(after, torch.random.get_rng_state())
    torch.testing.assert_close(logits, scores)
    torch.testing.assert_close(decoded, pixels)
    with torch.no_grad():
        torch.random.set_rng_state(initial)
        clean = baseline.network.encoder(images).hidden[:, 1:]
        torch.random.set_rng_state(initial)
        hidden = baseline.network.encoder(images.masked_fill(mask, 0)).hidden[:, 1:]
        weight = F.unfold(mask.float(), 8, stride=6).mean(1)
        error = (hidden - clean).square().mean(-1)
        expected = ((error * weight).sum(1) / weight.sum(1)).mean()
    assert expected > 0
    assert aux is not None
    torch.testing.assert_close(
        aux, 0.25 * expected + (0 if original is None else original)
    )
    aux.backward()
    assert any(
        p.grad is not None and p.grad.abs().sum() > 0
        for p in network.encoder.parameters()
    )
    assert all(p.grad is None for p in network.decoder.parameters())
    network.eval()
    with torch.no_grad():
        assert network(images, mask=mask)[2] is None


def labeled_pair():
    return torch.randn(2, 3, 32, 32), torch.tensor([0, 5]), torch.tensor([1, 999])


@pytest.mark.parametrize(
    "term",
    [
        ClassificationConsistencySupervisionConfig(),
        ClassificationConsistencySupervisionConfig(target=TargetOptions.LABELS),
        DifficultyPredictionSupervisionConfig(loss=SupervisionLossOptions.MSE),
        AuxiliaryTaskDiscoverySupervisionConfig(),
    ],
)
def test_task_targets_and_real_gradient(term):
    torch.manual_seed(47)
    model = joint_model(replace(term, diagnostics_flag=True))
    captures = []
    with model.network.register_forward_hook(lambda _, args, out: captures.append(out)):
        loss = model.training_step(labeled_pair(), 0)
    ((logits, pixels, aux),) = captures
    pixels.retain_grad()
    assert torch.isfinite(loss) and aux > 0
    plan = model.network.supervision
    assert next(v for k, v in plan.diagnostics.items() if k.endswith(".coverage")) == 1
    aux.backward()
    assert any(
        p.grad is not None and p.grad.abs().sum() > 0
        for p in model.network.encoder.parameters()
    )
    if not isinstance(term, ClassificationConsistencySupervisionConfig):
        assert any(
            p.grad is not None and p.grad.abs().sum() > 0 for p in plan.parameters()
        )
    assert all(p.grad is None for p in model.network.decoder.parameters())
    assert pixels.grad is None
    assert logits.shape == (2, 1140)
    count = plan.mask_step
    model.validation_step(labeled_pair(), 0)
    assert plan.mask_step == count


def test_unlabeled_examples_excluded_from_class_supervision():
    torch.manual_seed(13)
    model = joint_model(
        ClassificationConsistencySupervisionConfig(
            target=TargetOptions.LABELS, weight=0.25, diagnostics_flag=True
        )
    )
    captures = []
    with model.network.register_forward_hook(lambda _, args, out: captures.append(out)):
        model.training_step(
            (torch.randn(2, 3, 32, 32), torch.tensor([0, 6]), torch.tensor([1, -1])), 0
        )
    ((logits, _, aux),) = captures
    torch.testing.assert_close(
        aux, 0.25 * F.cross_entropy(logits[:1], torch.tensor([1])) / 2
    )
    assert (
        next(
            v
            for k, v in model.network.supervision.diagnostics.items()
            if k.endswith(".coverage")
        )
        == 0.5
    )


@pytest.mark.training
def test_ema_follows_only_optimizer_steps_and_resumes_strictly():
    torch.manual_seed(19)
    term = EmbeddingReconstructionSupervisionConfig(
        teacher_config=TeacherConfig(option=TeacherOptions.EMA, ema_decay=0.75),
        predictor_config=PredictorConfig(option=PredictorOptions.LINEAR),
    )
    model = joint_model(term)
    plan = model.network.supervision
    optimizer = model.configure_optimizers()
    assert {id(p) for p in plan.parameters()} <= {
        id(p) for group in optimizer.param_groups for p in group["params"]
    }
    reference = plan.encoder_averages[0]
    initial = [v.clone() for v in reference.buffers()]
    for _ in range(2):
        model.training_step(labeled_pair(), 0).backward()
    for before, current in zip(initial, reference.buffers(), strict=True):
        assert torch.equal(before, current)
    optimizer.step()
    changed = False
    for before, current, value in zip(
        initial, reference.buffers(), model.network.encoder.parameters(), strict=True
    ):
        torch.testing.assert_close(current, 0.75 * before + 0.25 * value)
        changed |= not torch.equal(before, current)
    assert changed
    resumed = joint_model(term)
    resumed.load_state_dict(model.state_dict(), strict=True)
    assert resumed.network.supervision.mask_step == 2
    for first, second in zip(
        reference.buffers(),
        resumed.network.supervision.encoder_averages[0].buffers(),
        strict=True,
    ):
        assert torch.equal(first, second)
    wrong = joint_model(replace(term, weight=0.63))
    with pytest.raises(ValueError, match="supervision"):
        wrong.load_state_dict(model.state_dict(), strict=True)
    checkpoint = {}
    model.on_save_checkpoint(checkpoint)
    resumed.on_load_checkpoint(checkpoint)
    with pytest.raises(ValueError):
        wrong.on_load_checkpoint(checkpoint)


def compressed(**extra):
    return joint_model(
        image_patch_size=5,
        image_patch_stride=3,
        recurrent_flag=True,
        recurrent_initial_iterations=2,
        recurrent_max_steps=2,
        recurrent_no_gradient_transition_count=0,
        recurrent_compression_slots=32,
        recurrent_compression_option=CompressionOptions.SOFT_SLOT,
        **extra,
    ).network


@pytest.mark.parametrize("dropout", [0.0, 0.25])
def test_comparison_bypasses_compression_only_on_same_masked_reference(dropout):
    torch.manual_seed(29)
    term = CompressionDistillationSupervisionConfig(weight=0.4, diagnostics_flag=True)
    model = compressed(compression_supervision_configs=[term])
    step = model.encoder.transformer.step
    step.block_model.layers[
        0
    ].model.self_attention_layer.model.processor.dropout_probability = dropout
    lengths = []
    inputs = []
    restored = []
    images = labeled_pair()[0]
    mask = model.spatial_mask(images, deterministic=True)
    state = torch.random.get_rng_state()
    with (
        model.encoder.patch.register_forward_pre_hook(
            lambda module, args: inputs.append(args[0].detach())
        ),
        step.block_model.register_forward_pre_hook(
            lambda module, args: lengths.append(args[0].hidden.shape[:2])
        ),
        step.compressor.register_forward_hook(
            lambda module, args, value: restored.append(value.hidden.detach().clone())
        ),
    ):
        _, _, aux = model(images, mask=mask)
    assert lengths == [(4, 101)] * 2
    after = torch.random.get_rng_state()
    assert len(restored) == 2
    for bypass in (False, True):
        expected = []
        torch.random.set_rng_state(state)
        with (
            torch.no_grad(),
            SupervisionContext.bind(SupervisionContext(torch.arange(2), bypass=bypass)),
            step.compressor.register_forward_hook(
                lambda m, a, y, results=expected: results.append(y.hidden.clone())
            ),
        ):
            model.encoder(images.masked_fill(mask, 0))
        if not bypass:
            assert torch.equal(after, torch.random.get_rng_state())
        for actual, reference in zip(restored, expected, strict=True):
            torch.testing.assert_close(
                actual.chunk(2)[int(bypass)], reference, atol=3e-6, rtol=1e-5
            )
    (incoming,) = inputs
    assert torch.equal(incoming, images.masked_fill(mask, 0).repeat(2, 1, 1, 1))
    assert aux.isfinite() and aux > 0
    aux.backward()
    assert any(
        p.grad is not None and p.grad.abs().sum() > 0
        for p in step.compressor.parameters()
    )


def test_slot_replay_and_restored_embedding_are_separate():
    torch.manual_seed(37)
    model = compressed(
        slot_supervision_configs=[
            EmbeddingReconstructionSupervisionConfig(
                mask_config=MaskingConfig(scope=MaskingScopeOptions.LOCAL, ratio=0.4),
                diagnostics_flag=True,
            )
        ],
        compression_supervision_configs=[
            EmbeddingReconstructionSupervisionConfig(diagnostics_flag=True)
        ],
    )
    sizes = []
    with model.encoder.transformer.step.block_model.register_forward_pre_hook(
        lambda module, args: sizes.append(args[0].hidden.shape)
    ):
        _, _, aux = model(labeled_pair()[0])
    assert sizes == [(6, 32, 8)] * 2
    terms = [
        value
        for key, value in model.supervision.diagnostics.items()
        if key.endswith(".loss")
    ]
    assert len(terms) == 2 and all(value > 0 for value in terms)
    torch.testing.assert_close(aux, sum(terms))
    aux.backward()
    assert any(
        p.grad is not None and p.grad.abs().sum() > 0
        for p in model.encoder.transformer.parameters()
    )


def test_unrelated_slots_cannot_be_paired_by_index():
    with pytest.raises(ValueError, match="local mask"):
        compressed(
            slot_supervision_configs=[EmbeddingReconstructionSupervisionConfig()]
        )
    with pytest.raises(ValueError, match="slot"):
        compressed(
            layer_supervision_configs=[EmbeddingReconstructionSupervisionConfig()]
        )


def test_router_gradient_from_live_preferences_preserves_balancing_loss():
    torch.manual_seed(91)
    path = (
        "transformer.layers.0.model.self_attention_layer.model.projector.sampler.router"
    )
    term = SimilarityPreservingRoutingSupervisionConfig(
        path=path, weight=0.23, max_pairs=512, diagnostics_flag=True
    )
    kwargs = dict(package="vit/expert_linear", num_experts=4, top_k=2)
    network = joint_model(router_supervision_configs=[term], **kwargs).network
    baseline = joint_model(**kwargs).network
    baseline.load_state_dict(network.state_dict(), strict=False)
    images = labeled_pair()[0]
    mask = network.spatial_mask(images, deterministic=True)
    initial = torch.random.get_rng_state()
    a, b, existing = baseline(images, mask=mask)
    torch.random.set_rng_state(initial)
    router = network.encoder.get_submodule(path)
    views = []
    calls = []
    with (
        network.encoder.register_forward_pre_hook(
            lambda m, a: calls.append(a[0].shape)
        ),
        router.register_forward_hook(
            lambda _, args, out: views.append((args[0], out.hidden))
        ),
    ):
        logits, decoded, aux = network(images, mask=mask)
    assert calls == [images.shape]
    ((inputs, scores),) = views
    assert existing is not None and existing > 0
    torch.testing.assert_close(a, logits)
    torch.testing.assert_close(b, decoded)
    support = F.unfold(mask.float(), 8, stride=6).mean(1)
    left, right = torch.tril_indices(25, 25, -1)
    weights = support[:, left] + support[:, right]

    def angles(x):
        values = x.reshape(26, 2, -1).transpose(0, 1)[:, 1:]
        return F.cosine_similarity(values[:, left], values[:, right], dim=-1)

    distance = (angles(scores) - angles(inputs.detach())).square()
    expected = ((distance * weights).sum(1) / weights.sum(1)).mean() * 0.23
    torch.testing.assert_close(aux, existing + expected)
    params = list(router.parameters())
    true_grads = torch.autograd.grad(aux, params, retain_graph=True)
    target_grads = torch.autograd.grad(expected, params)
    baseline_grads = torch.autograd.grad(
        existing, list(baseline.encoder.get_submodule(path).parameters())
    )
    assert sum(value.abs().sum() for value in target_grads) > 0
    for value, target, unchanged in zip(
        true_grads, target_grads, baseline_grads, strict=True
    ):
        torch.testing.assert_close(value, target + unchanged)


def test_protected_compression_prefix_survives_nested_layer_mask():
    term = EmbeddingReconstructionSupervisionConfig(
        mask_config=MaskingConfig(scope=MaskingScopeOptions.LOCAL, ratio=1.0)
    )
    network = joint_model(
        image_patch_size=5,
        image_patch_stride=3,
        recurrent_flag=True,
        recurrent_initial_iterations=2,
        recurrent_max_steps=2,
        recurrent_no_gradient_transition_count=0,
        recurrent_compression_slots=32,
        recurrent_compression_option=CompressionOptions.TOKEN_MERGE,
        layer_supervision_configs=[term],
        slot_supervision_configs=[term],
    ).network
    data = []
    from contextlib import ExitStack

    with ExitStack() as stack:
        for obj in network.supervision.objectives:
            stack.enter_context(
                obj.register_forward_pre_hook(lambda module, args: data.append(args[0]))
            )
        network(labeled_pair()[0])
    assert len(data) == 4
    for event in data:
        assert not event.valid[:, 0].any()
        assert event.weights[:, 0].sum() == 0
        assert event.valid[:, 1:].all() and event.weights[:, 1:].eq(1).all()


def test_no_local_class_head_without_protected_slot():
    with pytest.raises(ValueError, match="class token"):
        compressed(
            layer_supervision_configs=[
                ClassificationConsistencySupervisionConfig(
                    mask_config=MaskingConfig(scope=MaskingScopeOptions.LOCAL)
                )
            ]
        )


def test_layer_pairing_follows_completion_order_instead_of_module_registration():
    from emperor.supervision import FuturePredictionSupervisionConfig

    outer = "transformer.layers.0"
    inner = outer + ".model.self_attention_layer"
    term = FuturePredictionSupervisionConfig(
        path=outer,
        target_path=inner,
        predictor_config=PredictorConfig(option=PredictorOptions.DIRECT),
    )
    images = labeled_pair()[0]
    with pytest.raises(ValueError, match="later"):
        joint_model(layer_supervision_configs=[term]).network(images)
    model = joint_model(
        layer_supervision_configs=[replace(term, path=inner, target_path=outer)]
    )
    _, _, aux = model.network(images)
    assert aux > 0
    aux.backward()
    block = model.network.encoder.transformer.layers[0].model
    assert any(
        p.grad is not None and p.grad.abs().sum() > 0
        for p in block.self_attention_layer.parameters()
    )
    assert all(p.grad is None for p in block.feed_forward_layer.parameters())


def test_named_query_to_output_projection_pair_has_earlier_gradient():
    from emperor.supervision import FuturePredictionSupervisionConfig

    base = "transformer.layers.0.model.self_attention_layer.model.projector."
    source = base + "query_model.layers.0.model"
    destination = base + "output_model.layers.0.model"
    cfg = FuturePredictionSupervisionConfig(path=source, target_path=destination)
    network = joint_model(linear_supervision_configs=[cfg]).network
    aux = network(labeled_pair()[0])[2]
    assert aux > 0
    aux.backward()
    assert any(
        p.grad is not None and p.grad.abs().sum() > 0
        for p in network.encoder.get_submodule(source).parameters()
    )
    assert all(
        p.grad is None for p in network.encoder.get_submodule(destination).parameters()
    )


@pytest.mark.parametrize(
    "config",
    [
        EmbeddingReconstructionSupervisionConfig(
            frequency=FrequencyOptions.SELECTED, steps=(2,)
        ),
        EmbeddingReconstructionSupervisionConfig(
            frequency=FrequencyOptions.INTERVAL, interval=2
        ),
        EmbeddingReconstructionSupervisionConfig(
            reduction=ReductionOptions.WEIGHTED_MEAN, event_weights=(0.0, 1.0)
        ),
    ],
)
def test_output_rejects_schedules_that_can_never_apply(config):
    before = torch.random.get_rng_state()
    with pytest.raises(ValueError, match="one update"):
        joint_model(config)
    assert torch.equal(before, torch.random.get_rng_state())


@pytest.mark.parametrize(
    "config",
    [
        FuturePredictionSupervisionConfig(),
        ClassificationConsistencySupervisionConfig(target=TargetOptions.NEXT),
    ],
)
def test_different_layers_are_not_automatically_temporal_steps(config):
    with pytest.raises(ValueError, match="one update"):
        joint_model(stack_num_layers=2, layer_supervision_configs=[config])


@pytest.mark.parametrize(
    "loss", [SupervisionLossOptions.MSE, SupervisionLossOptions.COSINE]
)
def test_directional_guidance_requires_visible_input_per_row(loss):
    network = joint_model(JacobianMatchingSupervisionConfig(loss=loss)).network
    images = torch.randn(2, 3, 32, 32)
    mask = torch.ones((2, 1, 32, 32), dtype=torch.bool)
    _, _, aux = network(images, mask=mask)
    assert aux == 0 and aux.requires_grad
    assert next(iter(network.supervision.coverage.values())) == 0
    aux.backward()
    mask[1, :, 16:] = False
    _, _, aux = network(images, mask=mask)
    assert next(iter(network.supervision.coverage.values())) == 0.5
    assert torch.isfinite(aux)
    aux.backward()
    assert any(
        p.grad is not None and p.grad.abs().sum() > 0
        for p in network.encoder.parameters()
    )


def test_classification_guidance_can_use_its_head_without_returning_primary_logits():
    model = joint_model(ClassificationConsistencySupervisionConfig()).network
    logits, decoded, aux = model(torch.randn(2, 3, 32, 32), classify=False)
    assert logits is None and decoded is not None and aux > 0
    aux.backward()
    assert any(
        p.grad is not None and p.grad.abs().sum() > 0
        for p in model.classifier.parameters()
    )


@pytest.mark.parametrize(
    "term",
    [
        EmbeddingReconstructionSupervisionConfig(
            input_dim=5,
            predictor_config=PredictorConfig(option=PredictorOptions.LINEAR),
        ),
        AuxiliaryTaskDiscoverySupervisionConfig(num_classes=5),
        ClassificationConsistencySupervisionConfig(input_dim=20),
    ],
)
def test_known_widths_are_checked_when_binding_an_output(term):
    with pytest.raises(ValueError, match="input_dim|num_classes"):
        joint_model(term)


def test_feed_forward_hidden_layer_infers_its_own_prediction_width():
    base = "transformer.layers.0.model.feed_forward_layer.model.model.layers"
    term = EmbeddingReconstructionSupervisionConfig(
        path=base + ".0",
        predictor_config=PredictorConfig(option=PredictorOptions.LINEAR),
    )
    network = joint_model(layer_supervision_configs=[term]).network
    assert network.supervision.objectives[0].predictor.in_features == 32
    _, _, aux = network(labeled_pair()[0])
    aux.backward()
    assert network.supervision.objectives[0].predictor.weight.grad.abs().sum() > 0
    with pytest.raises(ValueError, match="width"):
        joint_model(linear_supervision_configs=[replace(term, path=base + ".*.model")])
    with pytest.raises(ValueError, match="width"):
        joint_model(
            layer_supervision_configs=[
                ClassificationConsistencySupervisionConfig(path=base + ".0")
            ]
        )


def test_patch_projection_cannot_use_the_final_token_grid():
    term = EmbeddingReconstructionSupervisionConfig(
        path="patch.embedding_model.layers.0.model"
    )
    with pytest.raises(ValueError, match="token"):
        joint_model(linear_supervision_configs=[term])


def test_soft_router_uses_live_token_slot_scores():
    from emperor.experts import SoftMixtureOfExpertsConfig

    term = SimilarityPreservingRoutingSupervisionConfig(
        weight=0.23, diagnostics_flag=True
    )
    network = joint_model(
        expert_option=SoftMixtureOfExpertsConfig,
        soft_moe_num_experts=2,
        soft_moe_slots_per_expert=1,
        router_supervision_configs=[term],
    ).network
    _, _, aux = network(labeled_pair()[0])
    assert next(iter(network.supervision.coverage.values())) == 1
    aux.backward()
    routers = [
        p for name, p in network.named_parameters() if ".soft_router.router." in name
    ]
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in routers)


def test_nested_vit_task_cannot_borrow_labels_from_another_image_batch():
    outer = joint_model(EmbeddingReconstructionSupervisionConfig())
    inner = joint_model(
        ClassificationConsistencySupervisionConfig(target=TargetOptions.LABELS)
    )
    images, source, labels = labeled_pair()

    def nested(network, inputs):
        with pytest.raises(ValueError, match="labels"):
            inner.network(inputs[0].flip(0))

    with outer.network.register_forward_pre_hook(nested):
        loss = outer.training_step((images, source, labels), 0)
    assert torch.isfinite(loss)
    assert torch.isfinite(inner.training_step((images, source, labels), 0))


@pytest.mark.parametrize(
    ("count", "config", "need"),
    [
        (
            1,
            EmbeddingReconstructionSupervisionConfig(
                mask_config=MaskingConfig(scope=MaskingScopeOptions.LOCAL)
            ),
            2,
        ),
        (
            1,
            EmbeddingReconstructionSupervisionConfig(
                mask_config=MaskingConfig(
                    scope=MaskingScopeOptions.LOCAL, option=MaskingOptions.SPAN
                )
            ),
            2,
        ),
        (
            1,
            RelationalDistillationSupervisionConfig(
                relation=RelationOptions.COSINE,
                mask_config=MaskingConfig(scope=MaskingScopeOptions.LOCAL, ratio=1.0),
            ),
            2,
        ),
        (
            2,
            RelationalDistillationSupervisionConfig(
                relation=RelationOptions.DISTANCE,
                mask_config=MaskingConfig(scope=MaskingScopeOptions.LOCAL),
            ),
            3,
        ),
        (
            2,
            RelationalDistillationSupervisionConfig(
                relation=RelationOptions.ANGLE,
                mask_config=MaskingConfig(scope=MaskingScopeOptions.LOCAL),
            ),
            3,
        ),
    ],
)
def test_fixed_slot_capacity_cannot_disable_every_comparison(count, config, need):
    before = torch.random.get_rng_state()
    with pytest.raises(ValueError, match=rf"at least {need} unprotected slots"):
        joint_model(
            recurrent_flag=True,
            recurrent_initial_iterations=2,
            recurrent_max_steps=2,
            recurrent_compression_option=CompressionOptions.SOFT_SLOT,
            recurrent_compression_slots=count,
            slot_supervision_configs=[config],
        )
    assert torch.equal(before, torch.random.get_rng_state())


@pytest.mark.parametrize("option", [MaskingOptions.FEATURES, MaskingOptions.TOKENS])
def test_one_slot_is_usable_with_a_mask_that_does_not_need_another_visible_position(
    option,
):
    term = EmbeddingReconstructionSupervisionConfig(
        mask_config=MaskingConfig(
            scope=MaskingScopeOptions.LOCAL, option=option, ratio=1.0
        ),
    )
    network = joint_model(
        recurrent_flag=True,
        recurrent_initial_iterations=2,
        recurrent_max_steps=2,
        recurrent_compression_option=CompressionOptions.SOFT_SLOT,
        recurrent_compression_slots=1,
        slot_supervision_configs=[term],
    ).network
    loss = network(labeled_pair()[0])[2]
    assert next(iter(network.supervision.coverage.values())).item() == 1
    assert loss.isfinite() and loss > 0


def test_manually_configured_class_consistency_requires_a_classification_head():
    from emperor.experiments import ImageClassificationReconstructionObjective

    package = model_package("vit/linear")
    config = package.build_configuration(
        experiment_task=TASK,
        config_overrides=ENCODER
        | {"objective": ImageClassificationReconstructionObjective.RECONSTRUCTION},
    )
    before = torch.random.get_rng_state()
    with pytest.raises(ValueError, match="classifier"):
        package.build_model(
            replace(
                config,
                supervision_configs=(ClassificationConsistencySupervisionConfig(),),
            )
        )
    assert torch.equal(before, torch.random.get_rng_state())


@pytest.mark.parametrize(
    "package",
    [
        "vit/linear",
        "vit/linear_adaptive",
        "vit/expert_linear",
        "vit/expert_linear_adaptive",
    ],
)
def test_packed_vit_ema_matches_frozen_encoder_after_parameter_drift(package):
    from copy import deepcopy

    torch.manual_seed(127)
    term = EmbeddingReconstructionSupervisionConfig(
        teacher_config=TeacherConfig(option=TeacherOptions.EMA)
    )
    model = joint_model(term, package=package).network
    reference = deepcopy(model.encoder)
    with torch.no_grad():
        for parameter in model.encoder.parameters():
            parameter.add_(torch.randn_like(parameter) * 0.05)
    images = labeled_pair()[0]
    mask = model.spatial_mask(images, deterministic=True)
    state = torch.random.get_rng_state()
    packed = []
    with model.encoder.register_forward_hook(lambda m, a, y: packed.append(y.hidden)):
        model(images, mask=mask)
    (hidden,) = packed
    assert hidden.shape == (4, 26, 8)
    with torch.no_grad():
        torch.random.set_rng_state(state)
        torch.testing.assert_close(hidden[2:], reference(images).hidden)
        torch.random.set_rng_state(state)
        torch.testing.assert_close(
            hidden[:2], model.encoder(images.masked_fill(mask, 0)).hidden
        )


@pytest.mark.parametrize(
    "settings",
    [
        dict(
            layer_compression_option=CompressionOptions.SOFT_SLOT,
            layer_compression_slots=8,
        ),
        dict(package="vit/expert_linear", num_experts=4, top_k=2),
        dict(package="vit/expert_linear_adaptive", num_experts=4, top_k=2),
    ],
)
def test_padded_compression_preserves_nested_outputs_and_expert_loss(settings):
    torch.manual_seed(29)
    term = CompressionDistillationSupervisionConfig(
        weight=0.4, path="transformer.step.compressor"
    )
    model = compressed(compression_supervision_configs=[term], **settings)
    images = labeled_pair()[0]
    mask = model.spatial_mask(images, deterministic=True)
    state = torch.random.get_rng_state()
    packed = []
    with model.encoder.register_forward_hook(
        lambda m, a, y: packed.append((y.hidden, y.loss))
    ):
        model(images, mask=mask)
    torch.random.set_rng_state(state)
    expected = model.encoder(images.masked_fill(mask, 0))
    ((hidden, loss),) = packed
    torch.testing.assert_close(hidden[:2], expected.hidden, atol=5e-6, rtol=1e-5)
    torch.testing.assert_close(loss, expected.loss)
