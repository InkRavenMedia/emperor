import math

import pytest
import torch

from emperor.compression import (
    CompressionAxisOptions,
    CompressionConfig,
    CompressionOptions,
    DynamicChunkConfig,
    PatchLayoutConfig,
    SoftClusterConfig,
    SuperTokenConfig,
    TokenMergeConfig,
)
from emperor.layers import LayerState
from emperor.linears import LinearLayerConfig
from support.recurrent import RecordingBlockConfig

SUPER_TOKEN = CompressionOptions.SUPER_TOKEN
TOKEN_MERGE = CompressionOptions.TOKEN_MERGE


@pytest.mark.parametrize("option", [SUPER_TOKEN, TOKEN_MERGE])
@pytest.mark.parametrize(
    "dtype,weight,start,temperature",
    [(torch.float16, 100.0, 1024, 1.0), (torch.float32, 1e17, 2, 1e-38)],
)
def test_large_similarity_scores_keep_finite_positions_and_gradients(
    option, dtype, weight, start, temperature
):
    settings = SuperTokenConfig if option is SUPER_TOKEN else TokenMergeConfig
    module = (
        CompressionConfig(
            option=option,
            input_dim=1,
            max_slots=2,
            patch_layout=PatchLayoutConfig(rows=2, columns=2),
            method_config=settings(
                similarity_model_config=LinearLayerConfig(bias_flag=False),
                temperature=temperature,
            ),
        )
        .build()
        .to(dtype=dtype)
    )
    parameter = module.similarity_model.model.weight_params
    with torch.no_grad():
        parameter.fill_(weight)
    values = torch.arange(start, start + 4, dtype=dtype).view(1, 4, 1).requires_grad_()
    output = module(torch.nn.Identity(), LayerState(values)).hidden
    output.float().mean().backward()
    assert output.isfinite().all() and values.grad.isfinite().all()
    assert parameter.grad.isfinite().all()


@pytest.mark.parametrize(
    "option",
    [
        SUPER_TOKEN,
        TOKEN_MERGE,
        CompressionOptions.DYNAMIC_CHUNK,
        CompressionOptions.SOFT_CLUSTER,
    ],
)
@pytest.mark.parametrize("autocast", [False, True])
def test_tiny_temperature_respects_half_precision_score_gradients(option, autocast):
    linear = LinearLayerConfig(bias_flag=False)
    spatial = option in (SUPER_TOKEN, TOKEN_MERGE)
    boundary = option is CompressionOptions.DYNAMIC_CHUNK
    if spatial:
        settings = SuperTokenConfig if option is SUPER_TOKEN else TokenMergeConfig
        method = settings(temperature=1e-8, similarity_model_config=linear)
    elif boundary:
        method = DynamicChunkConfig(temperature=1e-8, boundary_model_config=linear)
    else:
        method = SoftClusterConfig(temperature=1e-8, scorer_config=linear)
    dtype = torch.float32 if autocast else torch.float16
    module = (
        CompressionConfig(
            option=option,
            input_dim=1,
            max_slots=1 if boundary else 2,
            patch_layout=PatchLayoutConfig(rows=2, columns=2) if spatial else None,
            method_config=method,
        )
        .build()
        .to(dtype=dtype)
    )
    (parameter,) = module.parameters()
    with torch.no_grad():
        if option is CompressionOptions.SOFT_CLUSTER:
            parameter.copy_(torch.tensor([[1.0, -1.0]]))
        else:
            parameter.fill_(1.0 if option is SUPER_TOKEN else 0.0)
    values = torch.arange(4, dtype=dtype).view(1, 4, 1).requires_grad_()
    with torch.autocast("cpu", dtype=torch.float16, enabled=autocast):
        y = module(torch.nn.Identity(), LayerState(values)).hidden
    y[0, 0].float().sum().backward()
    assert y.isfinite().all() and values.grad.isfinite().all()
    assert parameter.grad.isfinite().all()


def test_super_token_refines_spatial_centers_and_reuses_final_assignments():
    module = (
        CompressionConfig(
            option=SUPER_TOKEN,
            input_dim=3,
            max_slots=2,
            patch_layout=PatchLayoutConfig(rows=2, columns=3),
            method_config=SuperTokenConfig(
                neighbors=2, refinement_iterations=2, temperature=0.7
            ),
        )
        .build()
        .double()
    )
    block = RecordingBlockConfig().build().double()
    with torch.no_grad():
        block.scale.fill_(1.5)
    tokens = torch.arange(36, dtype=torch.float64).cos().view(2, 3, 6).transpose(1, 2)
    tokens.requires_grad_()
    actual = module(block, LayerState(tokens)).hidden

    # The left two columns and rightmost column form the two initial cells.
    centers = torch.stack(
        (tokens[:, [0, 1, 3, 4]].mean(1), tokens[:, [2, 5]].mean(1)), dim=1
    )
    for _ in range(2):
        scores = tokens @ centers.transpose(1, 2) / (math.sqrt(3) * 0.7)
        affinity = scores.softmax(dim=-1)
        centers = (affinity.transpose(1, 2) @ tokens) / affinity.sum(1).unsqueeze(-1)
    expected = affinity @ (centers * 1.5)
    torch.testing.assert_close(block.calls[0].hidden, centers)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(
        torch.autograd.grad(actual.square().sum(), tokens)[0],
        torch.autograd.grad(expected.square().sum(), tokens)[0],
    )


@pytest.mark.parametrize(
    ("rows", "columns", "budget"),
    [(10, 10, 32), (1, 13, 6), (19, 1, 8), (2, 7, 14), (3, 4, 17), (2, 3, 2)],
)
def test_super_token_uses_nonempty_cells_and_protects_class_token(
    rows, columns, budget
):
    module = CompressionConfig(
        option=SUPER_TOKEN,
        input_dim=32,
        max_slots=budget,
        patch_layout=PatchLayoutConfig(rows=rows, columns=columns, prefix_tokens=1),
    ).build()
    tokens = torch.full((2, rows * columns + 1, 32), 3.0)
    tokens[:, 0] = -9.0
    block = RecordingBlockConfig().build()
    with torch.no_grad():
        block.scale.fill_(-2.0)
    result = module(block, LayerState(tokens)).hidden
    torch.testing.assert_close(block.calls[0].hidden, tokens[:, :budget])
    torch.testing.assert_close(result, tokens * -2.0)
    assert not module.state_dict()


def test_super_token_uses_local_neighborhood_and_reverses_spatial_packing():
    module = CompressionConfig(
        option=SUPER_TOKEN,
        input_dim=1,
        max_slots=4,
        patch_layout=PatchLayoutConfig(rows=4, columns=4),
        method_config=SuperTokenConfig(neighbors=1),
    ).build()
    tokens = torch.arange(16.0).reshape(1, 16, 1)
    block = RecordingBlockConfig().build()
    result = module(block, LayerState(tokens)).hidden
    centers = torch.tensor([2.5, 4.5, 10.5, 12.5]).reshape(1, 4, 1)
    torch.testing.assert_close(block.calls[0].hidden, centers)
    order = [0, 0, 1, 1, 0, 0, 1, 1, 2, 2, 3, 3, 2, 2, 3, 3]
    torch.testing.assert_close(result, centers[:, order])


def test_super_token_excludes_distant_neighbors_and_falls_back_on_empty_support():
    module = CompressionConfig(
        option=SUPER_TOKEN,
        input_dim=1,
        max_slots=4,
        patch_layout=PatchLayoutConfig(rows=1, columns=8),
        method_config=SuperTokenConfig(neighbors=3),
    ).build()
    tokens = torch.arange(1.0, 9.0).reshape(1, 8, 1)
    tokens[:, 2:] *= 1000
    block = RecordingBlockConfig().build()
    result = module(block, LayerState(tokens)).hidden
    centers = tokens.reshape(1, 4, 2).mean(-1)
    logits = tokens * centers.unsqueeze(1)
    logits[:, :4, -1] = -torch.inf
    logits[:, 4:, 0] = -torch.inf
    weights = logits.softmax(-1)
    mass = weights.sum(dim=1)
    assert mass[0, 0] == 0
    pooled = (weights * tokens).sum(dim=1) / mass.clamp_min(torch.finfo(mass.dtype).eps)
    pooled = torch.where(mass > torch.finfo(mass.dtype).eps, pooled, centers)
    torch.testing.assert_close(block.calls[0].hidden, pooled.unsqueeze(-1))
    torch.testing.assert_close(result, weights @ pooled.unsqueeze(-1))


def test_token_merge_composes_multiple_passes_by_mass_and_membership():
    module = (
        CompressionConfig(
            option=TOKEN_MERGE,
            input_dim=1,
            max_slots=3,
            patch_layout=PatchLayoutConfig(rows=2, columns=4, prefix_tokens=1),
        )
        .build()
        .double()
    )
    tokens = (
        torch.tensor(
            [100.0, 0.0, 0.2, 0.3, 1.0, 1.1, 10.0, 10.5, 11.0], dtype=torch.float64
        )
        .view(1, 9, 1)
        .requires_grad_()
    )
    block = RecordingBlockConfig().build().double()
    with torch.no_grad():
        block.scale.fill_(0.5)
    actual = module(block, LayerState(tokens)).hidden
    # One round gives masses [1, 2, 2, 3], the second [3, 5].
    groups = torch.stack(
        (tokens[:, 0], tokens[:, 1:4].mean(1), tokens[:, 4:].mean(1)), dim=1
    )
    torch.testing.assert_close(block.calls[0].hidden, groups)
    expected = groups[:, [0, 1, 1, 1, 2, 2, 2, 2, 2]] * 0.5
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(
        torch.autograd.grad(actual.square().sum(), tokens)[0],
        torch.autograd.grad(expected.square().sum(), tokens)[0],
    )


def test_token_merge_ranks_pairs_per_example_and_breaks_ties_in_order():
    module = CompressionConfig(option=TOKEN_MERGE, input_dim=1, max_slots=4).build()
    tokens = torch.tensor([[0, 1, 2, 3, 4], [0, 1, 2, 5, 5.5]]).unsqueeze(-1)
    expected = torch.tensor([[0.5, 0.5, 2, 3, 4], [0, 1, 2, 5.25, 5.25]]).unsqueeze(-1)
    for batch in ([0, 1], [1, 0], [1], [0]):
        block = RecordingBlockConfig().build()
        result = module(block, LayerState(tokens[batch])).hidden
        assert block.calls[0].hidden.size(1) == 4
        torch.testing.assert_close(result, expected[batch])


def test_token_merge_can_merge_independent_features_to_one_slot():
    module = CompressionConfig(
        option=TOKEN_MERGE,
        input_dim=7,
        max_slots=1,
        axis=CompressionAxisOptions.FEATURE,
    ).build()
    tokens = torch.arange(42.0).reshape(2, 7, 3).transpose(1, 2)
    block = RecordingBlockConfig().build()
    result = module(block, LayerState(tokens)).hidden
    averages = tokens.mean(-1, keepdim=True)
    torch.testing.assert_close(block.calls[0].hidden, averages)
    torch.testing.assert_close(result, averages.expand_as(tokens))


def test_learned_token_merge_conserves_each_members_mass_across_rounds():
    module = (
        CompressionConfig(
            option=TOKEN_MERGE,
            input_dim=2,
            max_slots=1,
            method_config=TokenMergeConfig(
                similarity_model_config=LinearLayerConfig(bias_flag=False),
                temperature=0.5,
            ),
        )
        .build()
        .double()
    )
    with torch.no_grad():
        module.similarity_model.model.weight_params.copy_(torch.eye(2))
    tokens = (
        torch.linspace(-1, 1, 14, dtype=torch.float64).view(1, 7, 2).requires_grad_()
    )
    actual = module(RecordingBlockConfig().build().double(), LayerState(tokens)).hidden
    mass = torch.log1p(torch.exp(tokens.sum(dim=-1, keepdim=True)))
    average = (tokens * mass).sum(dim=1, keepdim=True) / mass.sum(dim=1, keepdim=True)
    expected = average.expand_as(tokens)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(
        torch.autograd.grad(actual.sum(), tokens)[0],
        torch.autograd.grad(expected.sum(), tokens)[0],
    )


@pytest.mark.parametrize("option", [SUPER_TOKEN, TOKEN_MERGE])
def test_similarity_model_affects_values_and_receives_gradients(option):
    template = LinearLayerConfig(bias_flag=False)
    settings = SuperTokenConfig if option is SUPER_TOKEN else TokenMergeConfig
    module = (
        CompressionConfig(
            option=option,
            input_dim=2,
            max_slots=2,
            patch_layout=PatchLayoutConfig(rows=2, columns=3),
            method_config=settings(similarity_model_config=template, temperature=0.8),
        )
        .build()
        .double()
    )
    tokens = (
        torch.arange(24, dtype=torch.float64).sin().reshape(2, 6, 2).requires_grad_()
    )
    block = RecordingBlockConfig().build().double()
    parameters = dict(module.named_parameters())
    assert list(parameters) == ["similarity_model.model.weight_params"]
    weight = parameters["similarity_model.model.weight_params"]
    with torch.no_grad():
        weight.zero_()
        baseline = module(block, LayerState(tokens)).hidden
        weight.copy_(torch.eye(2))
    result = module(block, LayerState(tokens)).hidden
    assert not torch.allclose(result, baseline)
    result.square().sum().backward()
    for tensor in (tokens, weight, block.scale):
        assert tensor.grad.isfinite().all() and tensor.grad.abs().sum() > 0
    assert template.input_dim is None and template.output_dim is None


@pytest.mark.parametrize("option", [SUPER_TOKEN, TOKEN_MERGE])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_spatial_methods_preserve_low_precision_and_finite_results(option, dtype):
    module = (
        CompressionConfig(
            option=option,
            input_dim=3,
            max_slots=4,
            patch_layout=PatchLayoutConfig(rows=3, columns=5),
        )
        .build()
        .to(dtype)
    )
    tokens = torch.linspace(-500, 500, 90, dtype=dtype).view(2, 15, 3).requires_grad_()
    block = RecordingBlockConfig().build().to(dtype)
    with torch.autocast("cpu", dtype=dtype):
        actual = module(block, LayerState(tokens)).hidden
    assert actual.dtype == dtype and actual.isfinite().all()
    actual.float().mean().backward()
    assert tokens.grad.isfinite().all()


@pytest.mark.parametrize("option", [SUPER_TOKEN, TOKEN_MERGE])
def test_tiny_temperature_is_safe_in_the_accumulation_dtype(option):
    settings = SuperTokenConfig if option is SUPER_TOKEN else TokenMergeConfig
    module = CompressionConfig(
        option=option,
        input_dim=2,
        max_slots=2,
        patch_layout=PatchLayoutConfig(rows=2, columns=3),
        method_config=settings(
            temperature=1e-38,
            similarity_model_config=LinearLayerConfig(bias_flag=False),
        ),
    ).build()
    weight = module.similarity_model.model.weight_params
    with torch.no_grad():
        weight.copy_(torch.eye(2))
    tokens = torch.tensor(
        [[[-2.0, -3.0], [0.0, 0.0], [1.0, 2.0], [3.0, 5.0], [4.0, 6.0], [8.0, 9.0]]],
        requires_grad=True,
    )
    result = module(torch.nn.Identity(), LayerState(tokens)).hidden
    assert result.isfinite().all()
    result.mean().backward()
    assert tokens.grad.isfinite().all() and weight.grad.isfinite().all()


@pytest.mark.parametrize(
    ("option", "settings", "message"),
    [
        (SUPER_TOKEN, SuperTokenConfig(neighbors=0), "neighbors"),
        (
            SUPER_TOKEN,
            SuperTokenConfig(neighbors=1, similarity_model_config=LinearLayerConfig()),
            "similarity_model_config",
        ),
        (
            SUPER_TOKEN,
            SuperTokenConfig(refinement_iterations=False),
            "refinement_iterations",
        ),
        (SUPER_TOKEN, SuperTokenConfig(temperature=float("inf")), "temperature"),
        (TOKEN_MERGE, TokenMergeConfig(temperature=-1.0), "temperature"),
        (TOKEN_MERGE, TokenMergeConfig(temperature=1.0), "similarity_model_config"),
    ],
)
def test_spatial_method_rejects_invalid_settings_before_initialization(
    option, settings, message
):
    config = CompressionConfig(
        option=option,
        input_dim=2,
        max_slots=3,
        method_config=settings,
        patch_layout=PatchLayoutConfig(rows=2, columns=2),
    )
    before = torch.random.get_rng_state()
    with pytest.raises(ValueError, match=message):
        config.build()
    assert torch.equal(torch.random.get_rng_state(), before)


@pytest.mark.parametrize(
    "method", [SUPER_TOKEN, TOKEN_MERGE, CompressionOptions.SPECTRAL]
)
def test_built_compressor_keeps_its_patch_layout_when_template_is_reused(method):
    layout = PatchLayoutConfig(rows=2, columns=3, prefix_tokens=1)
    module = CompressionConfig(
        option=method, input_dim=4, max_slots=3, patch_layout=layout
    ).build()
    x = torch.randn(2, 7, 4)
    expected = module(torch.nn.Identity(), LayerState(x)).hidden
    layout.prefix_tokens = 2
    actual = module(torch.nn.Identity(), LayerState(x)).hidden
    torch.testing.assert_close(actual, expected)


class _InPlaceUpdate(torch.nn.Module):
    def forward(self, state):
        state.hidden.add_(2)
        return state


def test_token_merge_short_sequence_does_not_alias_original_inputs():
    module = CompressionConfig(input_dim=2, max_slots=5, option=TOKEN_MERGE).build()
    x = torch.arange(16.0).reshape(2, 4, 2).requires_grad_()
    initial = x.detach().clone()
    updated = module(_InPlaceUpdate(), LayerState(x)).hidden
    torch.testing.assert_close(updated, initial + 2)
    torch.testing.assert_close(x, initial)
    updated.sum().backward()
    torch.testing.assert_close(x.grad, torch.ones_like(x))
