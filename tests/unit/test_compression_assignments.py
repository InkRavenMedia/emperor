"""Token-to-slot mass, independent reconstruction and position contracts."""

from copy import deepcopy
from dataclasses import replace

import pytest
import torch

from emperor.augmentations.adaptive_parameters import (
    AdaptiveLinearLayerConfig,
    AdaptiveParameterAugmentationConfig,
)
from emperor.compression import (
    CompressionConfig,
    CompressionOptions,
    CrossAttentionDecoderConfig,
    DecoderOptions,
    DynamicChunkConfig,
    LocalProjectionConfig,
    OptimalTransportConfig,
    SoftClusterConfig,
    TokenFuserDecoderConfig,
)
from emperor.layers import LayerState
from emperor.linears import LinearLayerConfig
from support.layers import linear_stack_config


class Square(torch.nn.Module):
    def forward(self, state):
        return replace(state, hidden=state.hidden.square())


@pytest.mark.parametrize("role", ["scorer", "boundary", "fuser"])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_autocast_projection_accepts_promoted_bias_output(role, dtype):
    child = AdaptiveLinearLayerConfig(
        bias_flag=True,
        adaptive_augmentation_config=AdaptiveParameterAugmentationConfig(),
    )
    if role == "scorer":
        settings = dict(option=CompressionOptions.SOFT_CLUSTER, scorer_config=child)
    elif role == "boundary":
        settings = dict(
            option=CompressionOptions.DYNAMIC_CHUNK,
            method_config=DynamicChunkConfig(boundary_model_config=child),
        )
    else:
        settings = dict(
            option=CompressionOptions.LOCAL_POOL,
            decoder_config=TokenFuserDecoderConfig(scorer_config=child),
        )
    module = CompressionConfig(input_dim=5, max_slots=3, **settings).build()
    values = torch.randn(2, 7, 5, dtype=dtype, requires_grad=True)
    with torch.autocast("cpu", dtype=dtype):
        output = module(Square(), LayerState(values)).hidden
    assert output.dtype == dtype and output.isfinite().all()
    output.float().square().mean().backward()
    assert values.grad.isfinite().all()


def test_soft_cluster_normalizes_mass_after_competition():
    torch.manual_seed(33)
    values = torch.randn(2, 7, 5, dtype=torch.float64, requires_grad=True)
    model = (
        CompressionConfig(
            option=CompressionOptions.SOFT_CLUSTER,
            method_config=SoftClusterConfig(temperature=0.7),
            input_dim=5,
            max_slots=3,
        )
        .build()
        .double()
    )
    logits = model.scorer.model(values)
    weights = (logits / 0.7).softmax(-1)
    centers = (weights.transpose(1, 2) @ values) / weights.sum(1).unsqueeze(-1)
    expected = weights @ centers.square()
    assert not torch.allclose(
        centers, (logits / 0.7).softmax(1).transpose(1, 2) @ values
    )
    actual = model(Square(), LayerState(values)).hidden
    torch.testing.assert_close(actual, expected)
    inputs = (values, *model.parameters())
    torch.testing.assert_close(
        torch.autograd.grad(actual.sum(), inputs),
        torch.autograd.grad(expected.sum(), inputs),
    )


@pytest.mark.parametrize("iterations", [1, 32])
def test_sinkhorn_large_row_offsets_preserve_probabilities_and_gradients(iterations):
    model = CompressionConfig(
        option=CompressionOptions.OPTIMAL_TRANSPORT,
        method_config=OptimalTransportConfig(iterations=iterations),
        input_dim=2,
        max_slots=2,
    ).build()
    scores = torch.tensor(
        [[[1e8, 1e8], [0.0, -25.0], [0.0, -25.0]]], requires_grad=True
    )
    centered = scores.detach().double()
    centered[:, 0] = 0
    centered.requires_grad_()
    reference = centered.exp()
    for _ in range(iterations):
        reference = reference / reference.sum(2, keepdim=True) / 3
        reference = reference / reference.sum(1, keepdim=True) / 2
    actual = model._log_plan(scores).exp()
    torch.testing.assert_close(actual, reference.float())
    (gradient,) = torch.autograd.grad(actual[0, 0, 1], scores)
    (expected,) = torch.autograd.grad(reference[0, 0, 1], centered)
    torch.testing.assert_close(gradient, expected.float())


@pytest.mark.parametrize(
    "method", [CompressionOptions.SOFT_CLUSTER, CompressionOptions.OPTIMAL_TRANSPORT]
)
@pytest.mark.parametrize(
    "dtype, magnitude", [(torch.float16, 100.0), (torch.float32, 1e30)]
)
def test_assignment_scores_with_overflowing_column_keep_constants(
    method, dtype, magnitude
):
    settings = (
        SoftClusterConfig
        if method is CompressionOptions.SOFT_CLUSTER
        else OptimalTransportConfig
    )
    model = (
        CompressionConfig(
            option=method,
            method_config=settings(
                temperature=1e-8, scorer_config=LinearLayerConfig(bias_flag=False)
            ),
            input_dim=1,
            max_slots=2,
        )
        .build()
        .to(dtype=dtype)
    )
    with torch.no_grad():
        model.scorer.model.weight_params.copy_(torch.tensor([[0.0, -magnitude]]))
    values = torch.full((1, 3, 1), 1024.0, dtype=dtype, requires_grad=True)
    output = model(torch.nn.Identity(), LayerState(values)).hidden
    torch.testing.assert_close(output, values)
    output.sum().backward()
    assert (
        values.grad.isfinite().all()
        and model.scorer.model.weight_params.grad.isfinite().all()
    )


def test_sinkhorn_marginals_and_reconstruction():
    torch.manual_seed(13)
    values = torch.randn(2, 7, 5, dtype=torch.float64, requires_grad=True)
    model = (
        CompressionConfig(
            option=CompressionOptions.OPTIMAL_TRANSPORT,
            method_config=OptimalTransportConfig(
                temperature=0.85, iterations=100, tolerance=1e-10
            ),
            input_dim=5,
            max_slots=3,
        )
        .build()
        .double()
    )
    scores = model.scorer.model(values)
    plan = (scores / 0.85).exp()
    for _ in range(100):
        plan = plan / plan.sum(2, keepdim=True) / 7
        plan = plan / plan.sum(1, keepdim=True) / 3
    slots, _, restore = model._compress(values, LayerState)
    torch.testing.assert_close(restore.sum(-1), torch.ones_like(values[..., 0]))
    torch.testing.assert_close(restore / 7, plan)
    torch.testing.assert_close(slots, 3 * plan.transpose(1, 2) @ values)
    output = model(Square(), LayerState(values)).hidden
    torch.testing.assert_close(output, 7 * plan @ slots.square())
    output.square().sum().backward()
    for tensor in (values, *model.parameters()):
        assert tensor.grad is not None and tensor.grad.isfinite().all()
    constant = values.detach().fill_(2)
    torch.testing.assert_close(
        model(Square(), LayerState(constant)).hidden, constant.square()
    )


@pytest.mark.parametrize(
    "method", [CompressionOptions.SOFT_SLOT, CompressionOptions.TOKEN_MIXER]
)
def test_token_fuser_uses_independent_sigmoids_without_native_parameters(method):
    config = CompressionConfig(
        input_dim=4,
        option=method,
        sequence_length=7 if method is CompressionOptions.TOKEN_MIXER else None,
        max_slots=3,
        decoder_config=TokenFuserDecoderConfig(
            scorer_config=LinearLayerConfig(bias_flag=False)
        ),
    )
    model = config.build().double()
    assert not hasattr(model, "decompression_model")
    values = torch.randn(2, 7, 4, dtype=torch.double, requires_grad=True)
    slots, _, context = model._compress(values, LayerState)
    assert context is None
    gates = model.decoder.scorer.model(values).sigmoid()
    expected = gates @ slots.square()
    result = model(Square(), LayerState(values)).hidden
    torch.testing.assert_close(result, expected)
    result.square().sum().backward()
    assert all(p.grad is not None for p in model.parameters())


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(method_config=OptimalTransportConfig()),
        dict(method_config=SoftClusterConfig(temperature=0)),
        dict(method_config=SoftClusterConfig(temperature=float("nan"))),
        dict(
            decoder_option=DecoderOptions.CROSS_ATTENTION,
            decoder_config=TokenFuserDecoderConfig(),
        ),
        dict(decoder_config=TokenFuserDecoderConfig(), generator_gate_flag=True),
    ],
)
def test_incompatible_settings_do_not_advance_rng(kwargs):
    before = torch.random.get_rng_state()
    with pytest.raises((TypeError, ValueError)):
        CompressionConfig(
            input_dim=4, max_slots=3, option=CompressionOptions.SOFT_CLUSTER, **kwargs
        ).build()
    torch.testing.assert_close(before, torch.random.get_rng_state())


@pytest.mark.parametrize(
    "changes",
    [
        {"iterations": True},
        {"iterations": 0},
        {"tolerance": -1},
        {"temperature": -1},
        {"tolerance": float("inf")},
        {"tolerance": float("nan")},
    ],
)
def test_invalid_transport_limits_do_not_allocate_weights(changes):
    before = torch.random.get_rng_state()
    with pytest.raises(ValueError, match="(iterations|temperature|tolerance)"):
        CompressionConfig(
            option=CompressionOptions.OPTIMAL_TRANSPORT,
            input_dim=2,
            max_slots=3,
            method_config=OptimalTransportConfig(**changes),
        ).build()
    assert torch.equal(before, torch.random.get_rng_state())


def test_positive_tolerance_stops_at_the_first_acceptable_pair_of_marginals():
    model = (
        CompressionConfig(
            option=CompressionOptions.OPTIMAL_TRANSPORT,
            input_dim=2,
            max_slots=2,
            method_config=OptimalTransportConfig(iterations=32, tolerance=0.1),
        )
        .build()
        .double()
    )
    scores = torch.tensor(
        [[[3.0, 1.0], [2.0, -1.0], [0.0, 1.0]]], dtype=torch.double, requires_grad=True
    )
    expected = scores.exp()
    for step in range(32):
        expected = expected / expected.sum(2, keepdim=True) / 3
        expected = expected / expected.sum(1, keepdim=True) / 2
        error = (expected.sum(2) - 1 / 3).abs().max()
        if error < 0.1:
            assert step > 0
            break
    assert 1e-3 < error < 0.1
    plan = model._log_plan(scores).exp()
    torch.testing.assert_close(plan, expected)
    torch.testing.assert_close(
        torch.autograd.grad(plan.square().sum(), scores),
        torch.autograd.grad(expected.square().sum(), scores),
    )


def test_tolerance_is_per_example_in_a_batch_of_unequal_convergence_rates():
    torch.manual_seed(4)
    model = (
        CompressionConfig(
            option=CompressionOptions.OPTIMAL_TRANSPORT,
            max_slots=4,
            input_dim=3,
            method_config=OptimalTransportConfig(tolerance=1e-3),
        )
        .build()
        .double()
    )
    values = torch.randn(2, 9, 3, dtype=torch.double)
    values[1].mul_(20)
    values.requires_grad_()
    together = model(Square(), LayerState(values)).hidden
    separate = torch.cat(
        [model(Square(), LayerState(row)).hidden for row in values.split(1)]
    )
    torch.testing.assert_close(together, separate)
    targets = (values, *model.parameters())
    torch.testing.assert_close(
        torch.autograd.grad(together.sum(), targets),
        torch.autograd.grad(separate.sum(), targets),
    )


@pytest.mark.parametrize(
    "method,settings",
    [
        (
            CompressionOptions.TOKEN_MIXER,
            dict(
                sequence_length=7,
                compression_model_config=LinearLayerConfig(bias_flag=1),
                decoder_option=DecoderOptions.TOKEN_FUSER,
            ),
        ),
        (
            CompressionOptions.LOCAL_PROJECTION,
            dict(
                method_config=LocalProjectionConfig(
                    decompression_model_config=LinearLayerConfig()
                ),
            ),
        ),
        (
            CompressionOptions.DYNAMIC_CHUNK,
            dict(
                decoder_option=DecoderOptions.CROSS_ATTENTION,
                method_config=DynamicChunkConfig(
                    boundary_model_config=replace(linear_stack_config(4), num_layers=0)
                ),
            ),
        ),
        (
            CompressionOptions.SOFT_CLUSTER,
            dict(
                decoder_option=DecoderOptions.TOKEN_FUSER,
                scorer_config=LinearLayerConfig(bias_flag=0),
            ),
        ),
    ],
)
def test_invalid_child_does_not_initialize_its_sibling(method, settings):
    template = CompressionConfig(input_dim=5, max_slots=3, option=method, **settings)
    original = deepcopy(template)
    rng = torch.random.get_rng_state()
    with pytest.raises((TypeError, ValueError), match="bias_flag|num_layers"):
        template.build()
    assert torch.equal(rng, torch.random.get_rng_state())
    assert template == original


def test_token_fuser_override_replaces_the_whole_model_and_mixes_only_real_slots():
    template = CompressionConfig(
        input_dim=2,
        max_slots=5,
        option=CompressionOptions.SOFT_CLUSTER,
        method_config=SoftClusterConfig(temperature=1.5),
        decoder_config=TokenFuserDecoderConfig(
            mix_slots_flag=False,
            scorer_config=LinearLayerConfig(bias_flag=False),
        ),
    )
    saved = deepcopy(template)
    module = template.build(
        CompressionConfig(
            method_config=SoftClusterConfig(temperature=0.25),
            decoder_config=TokenFuserDecoderConfig(mix_slots_flag=True),
        )
    ).double()
    assert template == saved
    assert module.temperature == 0.25
    decoder = module.decoder
    assert decoder.scorer.model.bias_params is not None
    values = torch.randn(2, 3, 2, dtype=torch.double, requires_grad=True)
    with torch.no_grad():
        decoder.mixing.copy_(torch.arange(25).reshape(5, 5) / 25)
    slots, _, context = module._compress(values, LayerState)
    assert context is None and slots.size(1) == 3
    gates = decoder.scorer.model(values)[..., :3].sigmoid()
    expected = gates @ (decoder.mixing[:3, :3] @ slots.square())
    actual = module(Square(), LayerState(values)).hidden
    torch.testing.assert_close(actual, expected)
    actual.sum().backward()
    assert decoder.mixing.grad[:3, :3].abs().sum() > 0
    assert not decoder.mixing.grad[3:].any() and not decoder.mixing.grad[:, 3:].any()
    with pytest.raises(TypeError, match="overrides"):
        decoder.cfg.build(CrossAttentionDecoderConfig())
    with pytest.raises(ValueError, match="max_slots"):
        decoder(values, torch.zeros(2, 6, 2), None, LayerState)
