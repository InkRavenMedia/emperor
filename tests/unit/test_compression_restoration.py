"""Restoration is independent of the method used to obtain compressed slots."""

from contextlib import ExitStack
from copy import deepcopy
from dataclasses import replace
from unittest.mock import patch

import pytest
import torch
from torch import nn

from emperor.attention import AttentionLayerState
from emperor.compression import (
    CompressionAxisOptions,
    CompressionConfig,
    CompressionOptions,
    PatchLayoutConfig,
    RestorationOptions,
)
from emperor.layers import LayerState
from emperor.linears import LinearLayerConfig
from emperor.nn import ForwardSchedule, SoftSlotRouting
from emperor.parametric import ParametricLayerState
from support.layers import linear_stack_config
from support.recurrent import RecordingBlockConfig, inner_thinking_config
from tests.unit.test_compression_token_mixer import _expert_model, adaptive_projection

APPEND_METHODS = tuple(
    method
    for method in CompressionOptions
    if method is not CompressionOptions.DYNAMIC_CHUNK
)


def append_config(option, **settings):
    return CompressionConfig(
        **dict(
            option=option,
            patch_layout=PatchLayoutConfig(rows=2, columns=3, prefix_tokens=1)
            if option is CompressionOptions.SUPER_TOKEN
            else None,
            input_dim=5,
            sequence_length=7,
            max_slots=3,
            restoration_option=RestorationOptions.PRESERVE_AND_APPEND,
        )
        | settings
    )


class ProcessSlots(nn.Module):
    def forward(self, state):
        assert state.loss is None
        self.processed = state.hidden * 2 + 1
        return replace(state, hidden=self.processed, loss=state.hidden.new_tensor(0.5))


@pytest.mark.parametrize(
    "option", [CompressionOptions.SOFT_SLOT, CompressionOptions.TOKEN_MIXER]
)
def test_default_restoration_accepts_existing_state_and_matches_known_output(option):
    config = CompressionConfig(input_dim=5, max_slots=3, option=option)
    if option is CompressionOptions.SOFT_SLOT:
        checkpoint = {
            "scorer.weight_params": torch.zeros(5, 3),
            "scorer.bias_params": torch.zeros(3),
        }
    else:
        config.sequence_length = 7
        checkpoint = {
            "compression_model.weight_params": torch.eye(7, 3),
            "compression_model.bias_params": torch.zeros(3),
            "decompression_model.weight_params": torch.eye(3, 7),
            "decompression_model.bias_params": torch.zeros(7),
        }
    values = torch.arange(70.0).reshape(2, 7, 5)
    expected = values.clone()
    if option is CompressionOptions.SOFT_SLOT:
        expected = values.mean(dim=1, keepdim=True).expand_as(values)
    else:
        expected[:, 3:] = 0
    for restoration in (None, RestorationOptions.DECOMPRESS):
        model = replace(config, restoration_option=restoration).build()
        assert model.restoration_option is RestorationOptions.DECOMPRESS
        model.load_state_dict(checkpoint, strict=True)
        actual = model(nn.Identity(), LayerState(values))
        torch.testing.assert_close(actual.hidden, expected)

    active = config.build(append_config(option, generator_gate_flag=True))
    projection = (
        "scorer" if option is CompressionOptions.SOFT_SLOT else "compression_model"
    )
    assert set(active.state_dict()) == {
        f"{projection}.weight_params",
        f"{projection}.bias_params",
        "generator_model.weight_params",
        "generator_model.bias_params",
        "generator_gate",
    }
    with pytest.raises(RuntimeError, match="Missing key"):
        active.load_state_dict(checkpoint, strict=True)
    clone = append_config(option, generator_gate_flag=True).build()
    clone.load_state_dict(active.state_dict(), strict=True)
    assert clone.generator_model is not active.generator_model
    assert clone.generator_gate is not active.generator_gate
    assert config.restoration_option is None


@pytest.mark.parametrize("option", APPEND_METHODS)
@pytest.mark.parametrize("gated", [False, True])
def test_preserve_processed_slots_and_project_only_missing_tokens(option, gated):
    model = (
        append_config(
            option,
            generator_model_config=LinearLayerConfig(bias_flag=True),
            generator_gate_flag=gated,
        )
        .build()
        .double()
    )
    assert model.restoration_option is RestorationOptions.PRESERVE_AND_APPEND
    assert getattr(model, "decompression_model", None) is None
    generator = model.generator_model
    assert generator.weight_params.shape == (3, 4)
    if gated:
        assert isinstance(model.generator_gate, nn.Parameter)
        assert model.generator_gate.ndim == 0
        assert model.generator_gate.item() == pytest.approx(0.01)
    else:
        assert model.generator_gate is None

    block = ProcessSlots()
    values = torch.randn(2, 5, 7, dtype=torch.double, requires_grad=True)
    state = LayerState(values.transpose(1, 2), loss=values.new_tensor(1.25))
    result = model(block, state)
    assert result.hidden.shape == state.hidden.shape
    assert result.loss.item() == 1.75
    assert torch.equal(result.hidden[:, :3], block.processed)
    expected = block.processed.transpose(1, 2) @ generator.weight_params
    expected = (expected + generator.bias_params).transpose(1, 2)
    if gated:
        expected = model.generator_gate * expected
    torch.testing.assert_close(result.hidden[:, 3:], expected)
    result.hidden[:, 3:].square().sum().backward()
    for parameter in (values, generator.weight_params, generator.bias_params):
        assert torch.isfinite(parameter.grad).all() and parameter.grad.count_nonzero()
    if gated:
        assert model.generator_gate.grad.item() > 0


@pytest.mark.parametrize("option", APPEND_METHODS)
def test_initial_gate_attenuates_the_ungated_suffix_in_low_precision(option):
    gated = append_config(option, generator_gate_flag=True).build().bfloat16()
    ungated = append_config(option).build().bfloat16()
    weights = gated.state_dict()
    scale = weights.pop("generator_gate")
    ungated.load_state_dict(weights, strict=True)
    state = LayerState(torch.randn(2, 7, 5, dtype=torch.bfloat16))
    plain = ungated(ProcessSlots(), state)
    scaled = gated(ProcessSlots(), state)
    assert scaled.hidden.dtype == state.hidden.dtype
    assert torch.equal(scaled.hidden[:, :3], plain.hidden[:, :3])
    assert torch.equal(scaled.hidden[:, 3:], plain.hidden[:, 3:] * scale)
    assert 0 < scaled.hidden[:, 3:].norm() < plain.hidden[:, 3:].norm()
    assert scaled.loss == plain.loss


@pytest.mark.parametrize("option", APPEND_METHODS)
def test_autocast_preserves_the_processed_dtype_and_generator_gradients(option):
    model = append_config(option, generator_gate_flag=True).build()
    state = LayerState(torch.randn(2, 7, 5))
    block = ProcessSlots()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        result = model(block, state)
    assert result.hidden.dtype == state.hidden.dtype
    assert torch.equal(result.hidden[:, :3], block.processed)
    result.hidden[:, 3:].square().sum().backward()
    assert model.generator_gate.grad.count_nonzero()
    assert model.generator_model.weight_params.grad.count_nonzero()


@pytest.mark.parametrize("option", APPEND_METHODS)
def test_gate_can_silence_only_the_generated_suffix(option):
    model = append_config(option, generator_gate_flag=True).build()
    with torch.no_grad():
        model.generator_gate.zero_()
    block = ProcessSlots()
    result = model(block, LayerState(torch.randn(2, 7, 5)))
    assert torch.equal(result.hidden[:, :3], block.processed)
    assert result.hidden[:, 3:].count_nonzero() == 0


@pytest.mark.parametrize("option", APPEND_METHODS)
def test_no_missing_positions_bypasses_generator_and_gate(option):
    config = append_config(
        option,
        max_slots=7,
        generator_model_config=adaptive_projection(),
        generator_gate_flag=True,
    )
    model = config.build()
    assert model.generator_model is model.generator_gate is None
    assert not any("generator" in name for name in model.state_dict())
    block = ProcessSlots()
    result = model(block, LayerState(torch.randn(2, 7, 5)))
    assert torch.equal(result.hidden, block.processed)
    assert result.loss.item() == 0.5


def test_soft_slot_append_uses_dispatch_without_computing_combination(monkeypatch):
    def unexpected_combination(*args, **kwargs):
        pytest.fail("PRESERVE_AND_APPEND needs only dispatch weights")

    monkeypatch.setattr(
        SoftSlotRouting, "compute_routing_weights", unexpected_combination
    )
    monkeypatch.setattr(SoftSlotRouting, "decompress_slots", unexpected_combination)
    model = append_config(CompressionOptions.SOFT_SLOT).build()
    assert model.generator_gate is None
    values = torch.randn(2, 7, 5)
    logits = values @ model.scorer.weight_params + model.scorer.bias_params
    expected = logits.softmax(dim=1).transpose(1, 2) @ values
    result = model(nn.Identity(), LayerState(values))
    torch.testing.assert_close(result.hidden[:, :3], expected)


@pytest.mark.parametrize("option", CompressionOptions)
@pytest.mark.parametrize(
    "changes, error",
    [
        (dict(sequence_length=None), ValueError),
        (dict(sequence_length=2), ValueError),
        (dict(sequence_length=True), ValueError),
        (dict(axis=CompressionAxisOptions.FEATURE, sequence_length=None), ValueError),
        (dict(restoration_option="PRESERVE_AND_APPEND"), TypeError),
        (dict(generator_gate_flag=1), TypeError),
        (dict(decompression_model_config=LinearLayerConfig()), ValueError),
        (dict(restoration_option=None, generator_gate_flag=True), ValueError),
        (
            dict(restoration_option=None, generator_model_config=LinearLayerConfig()),
            ValueError,
        ),
    ],
)
def test_invalid_restoration_settings_fail_before_initialization(
    option, changes, error
):
    template = append_config(option, **changes)
    if option is CompressionOptions.SOFT_SLOT and template.restoration_option is None:
        template.sequence_length = None
    before = torch.random.get_rng_state()
    with pytest.raises(error):
        template.build()
    torch.testing.assert_close(torch.random.get_rng_state(), before)


def test_generator_cannot_recursively_compress_its_inputs():
    template = linear_stack_config(5)
    template.layer_config.compression_config = CompressionConfig(max_slots=2)
    with pytest.raises(ValueError, match="recurs"):
        append_config(
            CompressionOptions.SOFT_SLOT, generator_model_config=template
        ).build()


@pytest.mark.parametrize("option", APPEND_METHODS)
def test_fixed_layout_enforced_before_any_projection_or_processing(option):
    model = append_config(option).build()
    block = RecordingBlockConfig().build()
    calls = []
    values = torch.randn(2, 7, 5)
    padding = torch.zeros(2, 7, dtype=torch.bool)
    padding[1, 4:] = True
    causal = torch.ones(7, 7, dtype=torch.bool).triu(1)
    with ExitStack() as stack:
        compress = stack.enter_context(
            patch.object(model, "_compress", wraps=model._compress)
        )
        if option in (CompressionOptions.SOFT_SLOT, CompressionOptions.TOKEN_MIXER):
            projection = (
                model.scorer
                if option is CompressionOptions.SOFT_SLOT
                else model.compression_model
            )
            stack.enter_context(
                projection.register_forward_pre_hook(lambda *_: calls.append(True))
            )
        for state, match in (
            (LayerState(values[0]), "batch-first"),
            (LayerState(values.unsqueeze(0)), "batch-first"),
            (LayerState(values[:, :-1]), "sequence_length"),
            (LayerState(values[:, :0]), "sequence_length"),
            (AttentionLayerState(values, key_padding_mask=padding), "key_padding_mask"),
            (AttentionLayerState(values, attention_mask=causal), "attention_mask"),
            (ParametricLayerState(values, skip_mask=~padding[..., None]), "skip_mask"),
        ):
            with pytest.raises(ValueError, match=match):
                model(block, state)
        block.cfg.batch_first_flag = False
        with pytest.raises(ValueError, match="batch-first"):
            model(block, LayerState(values.transpose(0, 1)))
        block.cfg.batch_first_flag = True
        block.cfg.causal_attention_mask_flag = True
        with pytest.raises(ValueError, match="causal"):
            model(block, LayerState(values))
    compress.assert_not_called()
    assert not calls
    assert not block.calls


def test_outer_dynamic_soft_slot_cannot_strip_masks_before_nested_append():
    inner = linear_stack_config(5)
    inner.compression_config = append_config(CompressionOptions.SOFT_SLOT)
    block = inner.build()
    outer = CompressionConfig(input_dim=5, max_slots=7).build()
    values = torch.randn(2, 9, 5)
    padding = torch.zeros(2, 9, dtype=torch.bool)
    padding[1, -1] = True
    calls = []
    with outer.scorer.register_forward_pre_hook(lambda *_: calls.append(True)):
        with pytest.raises(ValueError, match="key_padding_mask"):
            outer(block, AttentionLayerState(values, key_padding_mask=padding))
    assert not calls
    assert outer(block, LayerState(values)).hidden.shape == values.shape


def test_inner_thinking_rejects_fixed_append_before_sampling():
    block = linear_stack_config(2)
    block.layer_config.compression_config = append_config(
        CompressionOptions.SOFT_SLOT, input_dim=2
    )
    before = torch.random.get_rng_state()
    with pytest.raises(ValueError, match="variable lengths"):
        inner_thinking_config(block_config=block).build()
    torch.testing.assert_close(torch.random.get_rng_state(), before)


@pytest.mark.parametrize("option", APPEND_METHODS)
def test_expert_generator_contributes_loss_once_per_image_without_gate_scaling(option):
    torch.manual_seed(29)
    model = (
        append_config(
            option,
            generator_model_config=_expert_model("sparse"),
            generator_gate_flag=True,
        )
        .build()
        .eval()
    )
    values = torch.randn(3, 7, 5, requires_grad=True)
    incoming = values.new_tensor(1.25, requires_grad=True)
    block = ProcessSlots()
    with ForwardSchedule.freeze():
        result = model(block, LayerState(values, loss=incoming))
        outputs = [
            model.generator_model.forward_sequence(image.transpose(1, 2))
            for image in block.processed.split(1)
        ]
    auxiliary = sum(output.loss for output in outputs)
    assert auxiliary.item() > 0
    torch.testing.assert_close(result.loss, incoming + 0.5 + auxiliary)
    generated = torch.cat([output.hidden for output in outputs]).transpose(1, 2)
    torch.testing.assert_close(result.hidden[:, 3:], generated * model.generator_gate)
    assert torch.autograd.grad(result.loss, incoming)[0].item() == 1


@pytest.mark.parametrize("option", APPEND_METHODS)
@pytest.mark.parametrize("shared", [False, True])
def test_adaptive_suffix_respects_image_boundaries_and_recurrent_counters(
    option, shared
):
    torch.manual_seed(41)
    template = adaptive_projection()
    model = (
        append_config(
            option,
            generator_model_config=template,
            share_parameters_flag=shared,
        )
        .build()
        .double()
    )
    serial = deepcopy(model)
    values = torch.randn(4, 7, 5, dtype=torch.double, requires_grad=True)
    block = nn.Identity()
    contexts = []
    adaptive = model.generator_model[0].model.adaptive_behaviour
    with adaptive.weight_model.register_forward_pre_hook(
        lambda module, args: contexts.append(args[1])
    ):
        packed = model(block, LayerState(values)).hidden
    retained = packed[:, :3]
    expected_contexts = (
        retained.mean(-1) if shared else retained.transpose(1, 2).reshape(-1, 3)
    )
    torch.testing.assert_close(torch.cat(contexts), expected_contexts)
    assert template.input_dim == template.output_dim == 11
    single = torch.cat(
        [serial(block, LayerState(image)).hidden for image in values.split(1)]
    )
    torch.testing.assert_close(packed, single)
    torch.testing.assert_close(model.state_dict(), serial.state_dict())
    with ForwardSchedule.freeze():
        changed = values.detach().clone()
        changed[1:] += 10
        reference = model(block, LayerState(values)).hidden[0]
        torch.testing.assert_close(
            reference, model(block, LayerState(changed)).hidden[0]
        )
    gradient = torch.autograd.grad(packed[0, 3:].square().sum(), values)[0]
    assert gradient[0].count_nonzero() and not gradient[1:].count_nonzero()
    counters = [
        buffer
        for name, buffer in model.generator_model.named_buffers()
        if name.endswith("decay_step")
    ]
    assert len(counters) == 2 and all(step.item() == 3 for step in counters)
    with ForwardSchedule.once_per_recurrent_run():
        for _ in range(6):
            model(block, LayerState(values))
    assert all(step.item() == 4 for step in counters)
