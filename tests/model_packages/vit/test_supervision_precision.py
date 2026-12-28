"""Exercise precision, simultaneous losses and real ViT compression boundaries."""

from contextlib import ExitStack

import pytest
import torch

from emperor.compression import CompressionOptions
from emperor.supervision import (
    ClassificationConsistencySupervisionConfig as Classifier,
)
from emperor.supervision import (
    CompressionDistillationSupervisionConfig as CompressionTerm,
)
from emperor.supervision import (
    EmbeddingReconstructionSupervisionConfig as Embedding,
)
from emperor.supervision import (
    GradientOptions,
    JacobianMatchingSupervisionConfig,
    LossConfig,
    MaskingConfig,
    MaskingScopeOptions,
    TeacherConfig,
)
from emperor.supervision import (
    SupervisionLossOptions as Loss,
)
from tests.model_packages.vit.test_supervision import joint_model, labeled_pair


@pytest.mark.parametrize("joint", [True, False])
@pytest.mark.parametrize(
    "term", [Embedding(), Classifier(), JacobianMatchingSupervisionConfig(epsilon=0.05)]
)
@pytest.mark.parametrize("package", ["vit/linear", "vit/linear_adaptive"])
def test_autocast_keeps_primary_gradients_and_finite_directional_targets(
    term, joint, package
):
    from dataclasses import replace

    torch.manual_seed(29)
    teacher = TeacherConfig(
        gradient=GradientOptions.BOTH if joint else GradientOptions.STUDENT
    )
    model = joint_model(
        replace(term, teacher_config=teacher, diagnostics_flag=True), package=package
    ).network
    baseline = joint_model(package=package).network
    baseline.load_state_dict(model.state_dict(), strict=False)
    images = labeled_pair()[0]
    mask = baseline.spatial_mask(images, deterministic=True)
    calls = []
    model.encoder.register_forward_pre_hook(lambda m, a: calls.append(a[0].shape))
    derivatives = []
    rng = torch.random.get_rng_state()
    for network in (baseline, model):
        torch.random.set_rng_state(rng)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            logits, reconstruction, aux = network(images, mask=mask)
            primary = (
                logits.float().square().mean() + reconstruction.float().abs().mean()
            )
        params = tuple(network.encoder.parameters())
        grads = torch.autograd.grad(
            primary, params, retain_graph=True, allow_unused=True
        )
        derivatives.append(grads)
    width = 10 if isinstance(term, JacobianMatchingSupervisionConfig) else 4
    assert calls == [(width, 3, 32, 32)]
    for actual, expected in zip(*derivatives, strict=True):
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-9)
    assert aux.isfinite() and aux.requires_grad and aux > 0
    aux.backward()
    grads = [p.grad for p in model.encoder.parameters() if p.grad is not None]
    assert (
        all(g.isfinite().all() for g in grads) and sum(g.abs().sum() for g in grads) > 0
    )


def test_vit020_joint_expert_adaptive_shares_one_reference_and_one_pixel_readout():
    torch.manual_seed(1187)
    model = joint_model(
        Embedding(),
        Classifier(),
        package="vit/expert_linear_adaptive",
        num_experts=4,
        top_k=2,
        hidden_dim=32,
        stack_num_layers=2,
        image_patch_size=5,
        image_patch_stride=3,
        recurrent_flag=True,
        recurrent_initial_iterations=2,
        recurrent_max_steps=2,
        recurrent_no_gradient_transition_count=0,
        recurrent_compression_slots=32,
        recurrent_compression_option=CompressionOptions.SOFT_SLOT,
    )
    step = model.network.encoder.transformer.step
    calls = []
    with ExitStack() as stack:
        for index, module in enumerate(
            (
                step.block_model,
                step.compressor,
                model.network.decoder,
                model.network.classifier,
            )
        ):
            stack.enter_context(
                module.register_forward_hook(
                    lambda m, x, y, i=index: calls.append(
                        (
                            i,
                            torch.is_grad_enabled(),
                            tuple((y.hidden if hasattr(y, "hidden") else y).shape),
                        )
                    )
                )
            )
        loss = model.training_step(labeled_pair(), 0)
    for i, length in [(0, 32), (1, 101)]:
        assert [(grad, shape) for index, grad, shape in calls if index == i] == [
            (True, (4, length, 32)) for _ in range(2)
        ]
    assert len([1 for i, *_ in calls if i == 2]) == 1
    assert [(grad, shape) for i, grad, shape in calls if i == 3] == [
        (True, (2, 1140)),
        (False, (2, 1140)),
    ]
    assert len(model.network.supervision.coverage) == 2
    assert loss.isfinite()
    loss.backward()
    assert any(
        p.grad is not None and p.grad.abs().sum() > 0
        for p in step.compressor.parameters()
    )


@pytest.mark.parametrize("level", ["layer", "recurrent"])
def test_local_restored_compression_makes_an_isolated_fork(level):
    term = Embedding(
        mask_config=MaskingConfig(scope=MaskingScopeOptions.LOCAL, ratio=0.4)
    )
    network = joint_model(
        recurrent_flag=True,
        recurrent_initial_iterations=2,
        recurrent_max_steps=2,
        recurrent_no_gradient_transition_count=0,
        compression_supervision_configs=[term],
        **{
            level + "_compression_option": CompressionOptions.SOFT_SLOT,
            level + "_compression_slots": 8,
        },
    ).network
    _, _, aux = network(labeled_pair()[0])
    assert aux.isfinite() and aux > 0
    aux.backward()
    compressors = [
        m
        for m in network.encoder.modules()
        if getattr(m, "supervision_site", None) == "COMPRESSION"
    ]
    assert any(
        p.grad is not None and p.grad.abs().sum() > 0
        for c in compressors
        for p in c.parameters()
    )


def test_compression_distillation_requires_a_restored_source_affected_by_compression():
    term = CompressionTerm(path="transformer.layers.0.model.self_attention_layer")
    with pytest.raises(ValueError, match="restored|slot"):
        joint_model(
            layer_compression_option=CompressionOptions.SOFT_SLOT,
            layer_compression_slots=8,
            layer_supervision_configs=[term],
        )


def test_difficulty_needs_the_primary_decoder_when_training_on_a_mask():
    from emperor.supervision import DifficultyPredictionSupervisionConfig

    network = joint_model(DifficultyPredictionSupervisionConfig()).network
    images = labeled_pair()[0]
    with pytest.raises(ValueError, match="requires reconstruction"):
        network(
            images,
            reconstruct=False,
            mask=network.spatial_mask(images, deterministic=True),
        )


def test_mixed_distances_share_one_reference_and_have_the_expected_gradient():
    torch.manual_seed(119)
    mixture = LossConfig(
        terms=(
            LossConfig(option=Loss.COSINE, weight=0.7),
            LossConfig(option=Loss.SMOOTH_L1, weight=0.3),
        )
    )
    model = joint_model(Embedding(loss=mixture, weight=0.1)).network
    images = labeled_pair()[0]
    mask = model.spatial_mask(images, deterministic=True)
    calls = []
    with model.encoder.register_forward_hook(
        lambda module, args, result: calls.append(result.hidden)
    ):
        _, _, loss = model(images, mask=mask)
    (packed,) = calls
    student, reference = packed.chunk(2)
    teacher = reference.detach()
    left, right = student[:, 1:], teacher[:, 1:]
    cosine = 1 - torch.nn.functional.cosine_similarity(left, right, dim=-1)
    smooth = torch.nn.functional.smooth_l1_loss(left, right, reduction="none").mean(-1)
    support = torch.nn.functional.unfold(mask.float(), 8, stride=6).mean(1)
    expected = (
        0.1 * ((support * (0.7 * cosine + 0.3 * smooth)).sum(1) / support.sum(1)).mean()
    )
    torch.testing.assert_close(loss, expected)
    torch.testing.assert_close(
        torch.autograd.grad(loss, packed)[0], torch.autograd.grad(expected, packed)[0]
    )
