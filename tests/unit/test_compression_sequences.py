"""Sequence isolation and restoration through the public compression interface."""

import weakref
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from emperor._validation import RecurrentSequenceLayout
from emperor.attention import AttentionLayerState
from emperor.compression import (
    CompressionAxisOptions,
    CompressionConfig,
    CompressionOptions,
    CrossAttentionDecoderConfig,
    DecoderOptions,
    DecoderQueryOptions,
    DynamicChunkConfig,
    PatchLayoutConfig,
)
from emperor.experts import MixtureOfExpertsLayerState
from emperor.layers import LayerState
from emperor.linears import LinearLayerConfig
from emperor.transformer import TransformerDecoderLayerState
from support.layers import linear_stack_config
from support.recurrent import RecordingBlockConfig

_FIXED = (CompressionOptions.TOKEN_MIXER, CompressionOptions.SUPER_TOKEN)
_VARIABLE = tuple(option for option in CompressionOptions if option not in _FIXED)
_DECODERS = (None, *DecoderOptions)


def _build(option, decoder=None):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(104)
        config = CompressionConfig(
            option=option,
            input_dim=4,
            max_slots=3,
            sequence_length=7 if option is CompressionOptions.TOKEN_MIXER else None,
            patch_layout=(
                PatchLayoutConfig(rows=2, columns=3, prefix_tokens=1)
                if option is CompressionOptions.SUPER_TOKEN
                else None
            ),
            decoder_option=decoder,
        )
        return config.build().double().eval()


def test_causal_prefix_loop_releases_unneeded_full_outputs_in_inference():
    state = LayerState(torch.randn(2, 12, 4))
    outputs = []

    def transition(prefix):
        assert not any(previous() is not None for previous in outputs)
        hidden = prefix.hidden.clone()
        outputs.append(weakref.ref(hidden))
        return LayerState(hidden)

    with torch.no_grad():
        result = RecurrentSequenceLayout(state).run_prefixes(transition)
    assert len(outputs) == 12
    torch.testing.assert_close(result.hidden, state.hidden)


class _SequenceFirstNestedBlock(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.cfg = SimpleNamespace(batch_first_flag=False)
        self.inner = CompressionConfig(
            option=CompressionOptions.LOCAL_POOL,
            input_dim=2,
            max_slots=1,
        ).build()

    def forward(self, state):
        return self.inner(torch.nn.Identity(), state)


class _SequenceFirstFeatureStack(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.cfg = SimpleNamespace(batch_first_flag=False)
        template = linear_stack_config(4)
        template.compression_config = CompressionConfig(
            axis=CompressionAxisOptions.FEATURE,
            option=CompressionOptions.LOCAL_POOL,
            max_slots=3,
        )
        template.layer_config.compression_config = CompressionConfig(
            option=CompressionOptions.LOCAL_POOL,
            max_slots=1,
        )
        self.stack = template.build()

    def forward(self, state):
        return self.stack(state)


def test_feature_compression_keeps_sequence_first_layout_in_nested_layer():
    torch.manual_seed(7)
    outer = (
        CompressionConfig(
            option=CompressionOptions.LOCAL_POOL,
            input_dim=4,
            max_slots=4,
        )
        .build()
        .double()
    )
    block = _SequenceFirstFeatureStack().double()
    x = torch.arange(84, dtype=torch.double).reshape(7, 3, 4).sin().requires_grad_()
    actual = outer(block, LayerState(x)).hidden
    expected = torch.cat(
        [outer(block, LayerState(row)).hidden for row in x.split(1, dim=1)], dim=1
    )
    torch.testing.assert_close(actual, expected)
    (gradient,) = torch.autograd.grad(actual[:, 0].sum(), x)
    assert gradient[:, 0].abs().sum() > 0 and not gradient[:, 1:].count_nonzero()


def test_nested_neutral_block_preserves_sequence_first_example_isolation():
    model = CompressionConfig(
        option=CompressionOptions.LOCAL_POOL,
        input_dim=2,
        max_slots=4,
    ).build()
    block = _SequenceFirstNestedBlock()
    x = torch.arange(42, dtype=torch.double).reshape(7, 3, 2).requires_grad_()
    together = model(block, LayerState(x)).hidden
    separate = torch.cat(
        [model(block, LayerState(row)).hidden for row in x.split(1, dim=1)], dim=1
    )
    torch.testing.assert_close(together, separate)
    (gradient,) = torch.autograd.grad(together[:, 0].sum(), x)
    assert gradient[:, 0].abs().sum() > 0
    assert gradient[:, 1:].count_nonzero() == 0


class _MixSlots(torch.nn.Module):
    """Make every slot depend on its peers, including the last slot."""

    def __init__(self, *, batch_first=True):
        super().__init__()
        self.cfg = SimpleNamespace(batch_first_flag=batch_first)
        self.scale = torch.nn.Parameter(torch.tensor(0.7, dtype=torch.double))
        self.calls = []

    def forward(self, state):
        assert state.loss is None
        assert getattr(state, "attention_mask", None) is None
        assert getattr(state, "key_padding_mask", None) is None
        if getattr(state, "skip_mask", None) is not None:
            assert state.skip_mask.all()
        slots = (
            state.hidden if self.cfg.batch_first_flag else state.hidden.transpose(0, 1)
        )
        assert 1 <= slots.size(1) <= 3
        self.calls.append(tuple(slots.shape))
        result = slots.sin() * self.scale + slots.mean(dim=1, keepdim=True)
        hidden = result if self.cfg.batch_first_flag else result.transpose(0, 1)
        return replace(state, hidden=hidden, loss=result.square().sum())


@pytest.mark.parametrize("option", tuple(CompressionOptions))
@pytest.mark.parametrize("decoder", _DECODERS)
def test_batch_matches_independent_outputs_losses_and_all_gradients(option, decoder):
    model = _build(option, decoder)
    block = _MixSlots()
    tokens = torch.arange(84, dtype=torch.double).cos().reshape(3, 4, 7).transpose(1, 2)
    tokens.requires_grad_()
    initial_loss = tokens.new_tensor(2.0)
    result = model(block, LayerState(tokens, loss=initial_loss))
    if option is CompressionOptions.DYNAMIC_CHUNK:
        assert sum(batch for batch, _, _ in block.calls) == tokens.size(0)
    else:
        assert block.calls == [(3, 3, 4)]
    independent = [model(block, LayerState(row)) for row in tokens.split(1)]
    expected = torch.cat([row.hidden for row in independent])
    expected_loss = initial_loss + sum(row.loss for row in independent)
    torch.testing.assert_close(result.hidden, expected)
    torch.testing.assert_close(result.loss, expected_loss)

    inputs = (tokens, block.scale, *model.parameters())
    actual_gradients = torch.autograd.grad(
        result.hidden.square().sum() + result.loss, inputs
    )
    expected_gradients = torch.autograd.grad(
        expected.square().sum() + expected_loss, inputs
    )
    torch.testing.assert_close(actual_gradients, expected_gradients)
    assert all(gradient.isfinite().all() for gradient in actual_gradients)
    with torch.no_grad():
        changed = tokens.clone()
        changed[0] += 5.0
        reordered = model(block, LayerState(changed[[2, 0, 1]])).hidden
    torch.testing.assert_close(reordered[[2, 0]], result.hidden[1:])


@pytest.mark.parametrize("option", _VARIABLE)
@pytest.mark.parametrize("decoder", _DECODERS)
def test_causal_holes_match_independent_prefixes_without_future_gradients(
    option, decoder
):
    model = _build(option, decoder)
    block = _MixSlots()
    valid = torch.tensor(
        [[1, 1, 0, 1, 1, 1, 1], [0, 1, 1, 1, 0, 1, 0], [0] * 7],
        dtype=torch.bool,
    )
    values = torch.arange(84, dtype=torch.double).sin().view(3, 7, 4)
    tokens = values.masked_fill(~valid[..., None], torch.nan).requires_grad_()
    padding = torch.zeros_like(tokens[..., 0]).masked_fill(~valid, -torch.inf)
    causal = torch.ones(7, 7, dtype=torch.bool).triu(1)
    state = AttentionLayerState(
        tokens,
        attention_mask=causal,
        key_padding_mask=padding,
        loss=tokens.new_tensor(3.0),
    )
    actual = model(block, state)
    assert actual.key_padding_mask is padding and actual.attention_mask is causal
    assert actual.hidden[~valid].count_nonzero() == 0

    expected_loss = state.loss
    with torch.no_grad():
        for batch, position in valid.nonzero().tolist():
            prefix = tokens[batch, : position + 1][valid[batch, : position + 1]]
            reference = model(block, LayerState(prefix.unsqueeze(0)))
            torch.testing.assert_close(
                actual.hidden[batch, position], reference.hidden[0, -1]
            )
            expected_loss = expected_loss + reference.loss
        torch.testing.assert_close(actual.loss, expected_loss)
        changed = tokens.clone()
        changed[:, 5:] += 10.0
        perturbed = model(block, replace(state, hidden=changed))
        torch.testing.assert_close(actual.hidden[:, :5], perturbed.hidden[:, :5])
    gradient = torch.autograd.grad(actual.hidden[:, :5].square().sum(), tokens)[0]
    assert gradient.isfinite().all() and gradient[:, :5].abs().sum() > 0
    assert gradient[:, 5:].count_nonzero() == 0
    assert gradient[~valid].count_nonzero() == 0


@pytest.mark.parametrize("option", _VARIABLE)
def test_sequence_first_inactive_rows_match_separate_compact_examples(option):
    model = _build(option, DecoderOptions.TOKEN_FUSER)
    valid = torch.tensor(
        [[1, 0, 1, 1, 1, 1, 0], [0, 1, 1, 1, 1, 0, 1], [1, 0, 0, 0, 0, 0, 1], [0] * 7],
        dtype=torch.bool,
    )
    values = torch.arange(112, dtype=torch.double).cos().view(4, 7, 4)
    tokens = values.masked_fill(~valid[..., None], torch.nan).requires_grad_()
    mask = valid.T.unsqueeze(-1)
    state = MixtureOfExpertsLayerState(tokens.transpose(0, 1), skip_mask=mask)
    block = _MixSlots(batch_first=False)
    actual = model(block, state)
    assert actual.skip_mask is mask
    packed = actual.hidden.transpose(0, 1)
    expected = torch.zeros_like(tokens)
    independent = _MixSlots()
    for batch in (2, 0, 1):
        sample = tokens[batch, valid[batch]].unsqueeze(0)
        result = model(independent, LayerState(sample))
        expected[batch, valid[batch]] = result.hidden.squeeze(0)
    torch.testing.assert_close(packed, expected)
    actual_gradient = torch.autograd.grad(packed.square().sum(), tokens)[0]
    expected_gradient = torch.autograd.grad(expected.square().sum(), tokens)[0]
    torch.testing.assert_close(actual_gradient, expected_gradient)
    assert actual_gradient[~valid].count_nonzero() == 0


@pytest.mark.parametrize("option", _VARIABLE)
def test_no_active_rows_preserve_loss_and_skip_block_and_decoder(option):
    model = _build(option, DecoderOptions.CROSS_ATTENTION)
    block = RecordingBlockConfig().build().double()
    values = torch.full((2, 4, 4), torch.nan, dtype=torch.double, requires_grad=True)
    loss = values.new_tensor(2.0)

    def reject_call(_module, _args):
        pytest.fail("The decoder received an empty batch")

    with model.decoder.register_forward_pre_hook(reject_call):
        for sample in (values[:0], values[:, :0], values):
            mask = torch.ones(sample.shape[:-1], dtype=torch.bool)
            state = AttentionLayerState(sample, key_padding_mask=mask, loss=loss)
            result = model(block, state)
            assert result.hidden.shape == sample.shape
            assert result.hidden.count_nonzero() == 0 and result.loss is loss
            result.hidden.sum().backward()
    assert not block.calls and values.grad.count_nonzero() == 0


@pytest.mark.parametrize(
    "option",
    [
        CompressionOptions.SOFT_SLOT,
        CompressionOptions.SOFT_CLUSTER,
        CompressionOptions.SUPER_TOKEN,
        CompressionOptions.LATENT_RESAMPLER,
        CompressionOptions.TOKEN_MERGE,
        CompressionOptions.OPTIMAL_TRANSPORT,
        CompressionOptions.DYNAMIC_CHUNK,
    ],
)
def test_native_restoration_keeps_routing_local_during_reentrant_calls(option):
    model = _build(option)
    block = _MixSlots()
    outer = torch.arange(56, dtype=torch.double).cos().view(2, 7, 4).requires_grad_()
    inner = torch.arange(28, dtype=torch.double).sin().view(1, 7, 4).requires_grad_()
    expected = model(block, LayerState(outer))
    other = model(_MixSlots(), LayerState(inner))
    calls = []

    def run_inner(_module, _args):
        calls.append(model(_MixSlots(), LayerState(inner)))

    with block.register_forward_pre_hook(run_inner):
        actual = model(block, LayerState(outer))
    torch.testing.assert_close(actual.hidden, expected.hidden)
    torch.testing.assert_close(actual.loss, expected.loss)
    assert len(calls) == len(block.calls) // 2
    for call in calls:
        torch.testing.assert_close(call.hidden, other.hidden)
    actual.hidden.square().sum().backward()
    assert outer.grad.abs().sum() > 0 and inner.grad is None


def test_dynamic_slot_buckets_keep_source_context_and_original_query_positions():
    model = (
        CompressionConfig(
            option=CompressionOptions.DYNAMIC_CHUNK,
            input_dim=2,
            max_slots=3,
            method_config=DynamicChunkConfig(
                boundary_model_config=LinearLayerConfig(bias_flag=False)
            ),
            decoder_config=CrossAttentionDecoderConfig(
                query_option=DecoderQueryOptions.LEARNED, max_positions=7
            ),
        )
        .build()
        .double()
    )
    with torch.no_grad():
        model.boundary.model.weight_params.copy_(torch.tensor([[1.0], [0.0]]))
    # NaN marks a hole. Positive logits after the first token start new chunks.
    hole = torch.nan
    logits = torch.tensor(
        [
            [-1, hole, 2, -3, 4, hole, -1],
            [hole, -1, hole, hole, -2, hole, hole],
            [-1, 2, hole, -1, -3, -1, hole],
            [hole, -1, -2, -3, -1, hole, -1],
            [-1, -2, -3, hole, hole, -1, 1],
        ],
        dtype=torch.double,
    )
    valid = logits.isfinite()
    tokens = torch.stack(
        (logits, torch.arange(7).expand_as(logits)), dim=-1
    ).requires_grad_()
    encoder = torch.arange(5, dtype=torch.double).reshape(5, 1, 1).expand(5, 11, 2)
    padding = torch.eye(5, 11, dtype=torch.bool)
    restrictions = torch.eye(10, 11, dtype=torch.bool)
    state = TransformerDecoderLayerState(
        hidden=tokens,
        target_key_padding_mask=~valid,
        encoder_output=encoder,
        encoder_padding_mask=padding,
        cross_attention_mask=restrictions[:, None].expand(-1, 7, -1),
    )
    positions = []

    def record_positions(_module, args):
        positions.append(args[0])

    block = RecordingBlockConfig().build().double()
    with model.decoder.query_embeddings.register_forward_pre_hook(record_positions):
        result = model(block, state)
    expected_groups = {(1,): 1, (3,): 1, (2, 4): 2, (0,): 3}
    for call, indices in zip(block.calls, positions, strict=True):
        rows = call.encoder_output[:, 0, 0].long()
        slots = expected_groups.pop(tuple(rows.tolist()))
        assert call.hidden.shape == (len(rows), slots, 2)
        assert call.target_key_padding_mask is None
        torch.testing.assert_close(call.encoder_padding_mask, padding[rows])
        heads = (2 * rows[:, None] + torch.arange(2)).flatten()
        torch.testing.assert_close(
            call.cross_attention_mask, restrictions[heads, None].expand(-1, slots, -1)
        )
        original_positions = valid[rows].nonzero()[:, 1].reshape(len(rows), -1)
        torch.testing.assert_close(indices, original_positions)
    assert not expected_groups
    assert (
        result.encoder_output is encoder
        and result.cross_attention_mask is state.cross_attention_mask
    )
    assert result.hidden.isfinite().all() and not result.hidden[~valid].count_nonzero()
    result.hidden.square().sum().backward()
    assert tokens.grad.isfinite().all() and not tokens.grad[~valid].count_nonzero()


@pytest.mark.parametrize(
    "option",
    [
        CompressionOptions.SUPER_TOKEN,
        CompressionOptions.TOKEN_MERGE,
        CompressionOptions.SPECTRAL,
    ],
)
def test_patch_layout_rejects_missing_patches_and_causal_masks_before_processing(
    option,
):
    model = CompressionConfig(
        option=option,
        input_dim=4,
        max_slots=3,
        patch_layout=PatchLayoutConfig(rows=2, columns=3, prefix_tokens=1),
    ).build()
    block = RecordingBlockConfig().build()
    values = torch.ones(2, 7, 4)
    padding = torch.zeros(2, 7, dtype=torch.bool)
    padding[0, 1] = True
    with pytest.raises(ValueError, match="key_padding_mask"):
        model(block, AttentionLayerState(values, key_padding_mask=padding))
    with pytest.raises(ValueError, match="attention_mask"):
        model(
            block,
            AttentionLayerState(values, attention_mask=torch.ones(7, 7).bool().triu(1)),
        )
    with pytest.raises(ValueError, match="sequence_length"):
        model(block, LayerState(values[:, :-1]))
    assert not block.calls
