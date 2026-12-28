"""Variable counts are real batches of contiguous, content-dependent means."""

from copy import deepcopy
from dataclasses import replace

import pytest
import torch

from emperor.attention import AttentionLayerState
from emperor.compression import (
    CompressionConfig,
    CompressionOptions,
    CrossAttentionDecoderConfig,
    DecoderOptions,
    DynamicChunkConfig,
    LatentResamplerConfig,
    LocalProjectionConfig,
    RestorationOptions,
    TokenFuserDecoderConfig,
)
from emperor.layers import LayerState
from emperor.linears import LinearLayerConfig
from support.attention import build_attention_config
from support.layers import linear_stack_config, recurrent_config
from tests.unit.test_compression_token_mixer import adaptive_projection


class RecordingSquare(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.calls = []

    def forward(self, state):
        self.calls.append(tuple(state.hidden.shape))
        assert state.loss is None
        return replace(
            state, hidden=state.hidden.square(), loss=state.hidden.sum() * 0 + 2
        )


def _model(decoder=None, slots=3, decoder_config=None):
    model = (
        CompressionConfig(
            option=CompressionOptions.DYNAMIC_CHUNK,
            input_dim=2,
            max_slots=slots,
            method_config=DynamicChunkConfig(
                boundary_model_config=LinearLayerConfig(bias_flag=False)
            ),
            decoder_option=decoder,
            decoder_config=decoder_config,
        )
        .build()
        .double()
    )
    with torch.no_grad():
        model.boundary.model.weight_params.copy_(torch.tensor([[1.0], [0.0]]))
    return model


def _tokens():
    logits = torch.tensor(
        [
            [-2, 1, -3, 5, 1, 0],
            [-2, -1, -4, -2, -5, -4],
            [0, -4, 1, -5, -3, -1],
            [1, -1, -4, -2, 4, -4],
        ]
    ).double()
    positions = torch.arange(6, dtype=torch.double).expand_as(logits)
    return torch.stack([logits, positions], dim=2).requires_grad_()


def test_dynamic_boundary_ranking_does_not_tie_distinct_saturated_probabilities():
    model = _model(slots=2).float()
    x = torch.tensor([[[0.0, 0.0], [18.0, 1.0], [22.0, 2.0]]])
    _, _, layout = model._compress(x, LayerState)
    assert layout.membership.tolist() == [[0, 0, 1]]


class _NestedProjection(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.module = CompressionConfig(
            option=CompressionOptions.LOCAL_PROJECTION,
            input_dim=2,
            max_slots=2,
            method_config=LocalProjectionConfig(
                compression_model_config=adaptive_projection()
            ),
        ).build()

    def forward(self, state):
        return self.module(torch.nn.Identity(), state)


@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("ragged", [False, True])
def test_mixed_slot_counts_keep_original_adaptive_schedule_order(nested, ragged):
    torch.manual_seed(7)
    model = _model(
        decoder_config=TokenFuserDecoderConfig(scorer_config=adaptive_projection())
    )
    block = _NestedProjection().double() if nested else torch.nn.Identity()
    serial, single_block = deepcopy((model, block))
    values = _tokens()
    valid = torch.ones_like(values[..., 0], dtype=torch.bool)
    if ragged:
        valid[1, 3:] = False
        valid[3, 1] = False
    together = model(block, AttentionLayerState(values, key_padding_mask=~valid)).hidden
    expected = torch.zeros_like(together)
    for i, mask in enumerate(valid):
        expected[i, mask] = serial(
            single_block, LayerState(values[i : i + 1, mask])
        ).hidden[0]
    torch.testing.assert_close(together, expected)
    torch.testing.assert_close(model.state_dict(), serial.state_dict())
    torch.testing.assert_close(block.state_dict(), single_block.state_dict())
    gradients = torch.autograd.grad(
        together.sum(),
        (values, *model.parameters(), *block.parameters()),
        allow_unused=True,
    )
    reference = torch.autograd.grad(
        expected.sum(),
        (values, *serial.parameters(), *single_block.parameters()),
        allow_unused=True,
    )
    torch.testing.assert_close(gradients, reference)


@pytest.mark.parametrize("reader", [False, True])
def test_custom_attention_batch_step_does_not_depend_on_another_rows_length(reader):
    torch.manual_seed(7)
    attention = build_attention_config(
        num_heads=1, embedding_dim=2, batch_first_flag=True
    )
    template = adaptive_projection()
    template.input_dim = template.output_dim = None
    attention.projection_model_config = template
    if reader:
        model = (
            CompressionConfig(
                input_dim=2,
                max_slots=3,
                option=CompressionOptions.LATENT_RESAMPLER,
                method_config=LatentResamplerConfig(attention_config=attention),
            )
            .build()
            .double()
        )
    else:
        model = _model(
            decoder_config=CrossAttentionDecoderConfig(attention_config=attention)
        )
    other = deepcopy(model)
    x = _tokens()
    x2 = x.detach().clone().requires_grad_()
    padding = torch.zeros_like(x[..., 0], dtype=torch.bool)
    changed = padding.clone()
    if reader:
        padding[0, -1] = True
        padding[1, -2:] = True
        changed[0:2, -2:] = True
    else:
        with torch.no_grad():
            x2[0].copy_(x2[1])
    output = model(
        torch.nn.Identity(), AttentionLayerState(x, key_padding_mask=padding)
    ).hidden
    altered = other(
        torch.nn.Identity(), AttentionLayerState(x2, key_padding_mask=changed)
    ).hidden
    torch.testing.assert_close(output[2:], altered[2:])
    torch.testing.assert_close(model.state_dict(), other.state_dict())
    gradients = torch.autograd.grad(output[2:].sum(), x)[0]
    reference = torch.autograd.grad(altered[2:].sum(), x2)[0]
    torch.testing.assert_close(gradients, reference)


@pytest.mark.parametrize("permutation", [[0, 1, 2, 3, 4, 5], [0, 2, 4, 1, 3, 5]])
@pytest.mark.parametrize("adaptive_decoder", [False, True])
def test_partitioning_an_adaptive_block_replays_one_batch_step(
    permutation, adaptive_decoder
):
    settings = (
        TokenFuserDecoderConfig(scorer_config=adaptive_projection())
        if adaptive_decoder
        else None
    )
    model = _model(decoder_config=settings)
    template = adaptive_projection()
    template.input_dim = template.output_dim = 2
    block = template.build().double()
    values = _tokens()[[0, 1, 2, 3, 2, 1]]
    padding = torch.zeros_like(values[..., 0], dtype=torch.bool)
    padding[1::2, -1] = True
    result = model(
        block,
        AttentionLayerState(values[permutation], key_padding_mask=padding[permutation]),
    )
    result.hidden.sum().backward()
    # One logical batch consumes warmup in the block. The independent
    # projection advances once per example, across both kinds of partitions.
    for module, expected in [(block, 0), (model, 5 if adaptive_decoder else None)]:
        counts = [
            v.item() for k, v in module.named_buffers() if k.endswith("decay_step")
        ]
        if expected is None:
            assert not counts
        else:
            assert counts and set(counts) == {expected}
            warmup = [
                v.item() for k, v in module.named_buffers() if k.endswith("warmup_step")
            ]
            assert set(warmup) == {1}


def test_dynamic_offsets_lengths_ties_gradients_and_auxiliary_losses():
    model = _model()
    block = RecordingSquare()
    tokens = _tokens()
    expected = []
    lengths = [[1, 2, 3], [6], [2, 4], [4, 2]]
    for sample, sizes in zip(tokens, lengths, strict=True):
        groups = []
        for group in sample.split(sizes):
            weights = group[:, :1].sigmoid() + 1
            mean = (weights * group).sum(0) / weights.sum()
            groups.append(mean.square().expand_as(group))
        expected.append(torch.cat(groups))
    state = LayerState(tokens, loss=tokens.new_tensor(7.0))
    _, _, layout = model._compress(tokens, LayerState)
    assert layout.offsets[0].tolist() == [0, 1, 3]
    assert layout.lengths.tolist() == [[1, 2, 3], [6, 0, 0], [2, 4, 0], [4, 2, 0]]
    result = model(block, state)
    torch.testing.assert_close(result.hidden, torch.stack(expected))
    assert block.calls == [(1, 1, 2), (2, 2, 2), (1, 3, 2)]
    assert result.loss.item() == 13
    result.hidden.sum().backward()
    assert model.boundary.model.weight_params.grad.abs().sum() > 0
    assert tokens.grad.isfinite().all()


@pytest.mark.parametrize("decoder", [None, *DecoderOptions])
def test_dynamic_reordering_and_padding_match_independent_gradients(decoder):
    torch.manual_seed(3)
    model = _model(decoder)
    values = _tokens()
    mask = torch.zeros(4, 6, dtype=torch.bool)
    mask[0, 2] = mask[2, 4] = True
    block = RecordingSquare()
    result = model(block, AttentionLayerState(values, key_padding_mask=mask)).hidden
    expected = torch.zeros_like(result)
    for index in (3, 0, 2, 1):
        active = ~mask[index]
        sample = model(block, LayerState(values[index : index + 1, active])).hidden
        expected[index, active] = sample[0]
    torch.testing.assert_close(result, expected)
    inputs = (values, *model.parameters())
    torch.testing.assert_close(
        torch.autograd.grad(result.sum(), inputs),
        torch.autograd.grad(expected.sum(), inputs),
    )


@pytest.mark.parametrize(
    "bad",
    [
        {"method_config": DynamicChunkConfig(threshold=-0.1)},
        {"method_config": DynamicChunkConfig(threshold=True)},
        {"method_config": DynamicChunkConfig(temperature=0)},
        {
            "restoration_option": RestorationOptions.PRESERVE_AND_APPEND,
            "sequence_length": 7,
        },
    ],
)
def test_invalid_dynamic_settings_fail_before_initialization(bad):
    before = torch.random.get_rng_state()
    with pytest.raises((ValueError, TypeError)):
        CompressionConfig(
            option=CompressionOptions.DYNAMIC_CHUNK, input_dim=2, max_slots=3, **bad
        ).build()
    assert torch.equal(before, torch.random.get_rng_state())


@pytest.mark.parametrize("recurrent", [False, True])
def test_variable_outer_counts_cannot_enclose_fixed_projections_before_rng(recurrent):
    stack = linear_stack_config(5)
    if recurrent:
        outer = recurrent_config()
        outer.input_dim = outer.output_dim = 5
        outer.block_config = stack
        inner = stack
    else:
        outer, inner = stack, stack.layer_config
    outer.compression_config = CompressionConfig(
        option=CompressionOptions.DYNAMIC_CHUNK, max_slots=4
    )
    inner.compression_config = CompressionConfig(
        option=CompressionOptions.TOKEN_MIXER, max_slots=2, sequence_length=4
    )
    before = torch.random.get_rng_state()
    with pytest.raises(ValueError, match="fixed sequence"):
        outer.build()
    assert torch.equal(before, torch.random.get_rng_state())


def test_chunk_native_context_restores_an_interleaved_call():
    model = _model()
    original = _tokens()
    slots, _, context = model._compress(original, LayerState)
    model(RecordingSquare(), LayerState(original.flip(1)))
    actual, _ = model._decompress(slots.square(), context, LayerState)
    torch.testing.assert_close(
        actual, model(RecordingSquare(), LayerState(original)).hidden
    )
