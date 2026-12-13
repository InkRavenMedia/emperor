"""Cross-owner contracts for chunked attention sources and token mixing."""

from dataclasses import replace

import pytest
import torch

from emperor.attention import AttentionSourceMemoryConfig
from emperor.augmentations.adaptive_parameters import SumGroupingConfig
from emperor.layers import LayerConfig
from tests.unit.test_attention_adaptive_grouping import (
    grouped_weight_projection_model_config,
)
from tests.unit.test_attention_model_mixer import _mixer_config
from tests.unit.test_attention_source_memory import attention_config


@pytest.mark.parametrize("parent", [attention_config, _mixer_config])
@pytest.mark.parametrize(
    "generator, error, message",
    [
        (object(), TypeError, "must be a ConfigBase"),
        (
            grouped_weight_projection_model_config(),
            ValueError,
            "grouping is unsupported",
        ),
        (
            LayerConfig(layer_model_config=attention_config()),
            ValueError,
            "mix contexts",
        ),
    ],
)
def test_invalid_memory_generator_preserves_random_state(
    parent, generator, error, message
):
    config = replace(
        parent(),
        source_memory_config=AttentionSourceMemoryConfig(
            grouping_config=SumGroupingConfig(chunk_size=2), model_config=generator
        ),
    )
    rng = torch.random.get_rng_state()
    with pytest.raises(error, match=message):
        config.build()
    assert torch.equal(torch.random.get_rng_state(), rng)


def test_all_excluded_chunks_skip_the_generator_and_accept_a_later_valid_call():
    memory = AttentionSourceMemoryConfig(
        embedding_dim=4, grouping_config=SumGroupingConfig(chunk_size=2)
    ).build()
    source = torch.arange(24, dtype=torch.float32).reshape(3, 2, 4)
    calls = []

    def record_inputs(module, inputs):
        calls.append(inputs[0].detach())

    with memory.model.register_forward_pre_hook(record_inputs):
        output, loss = memory.generate_source_memory(
            source,
            excluded_token_mask=torch.ones(3, 2, dtype=torch.bool),
            batch_first_flag=False,
        )
        assert calls == []
        assert loss is None
        torch.testing.assert_close(output, torch.zeros(2, 2, 4))
        memory.generate_source_memory(source, batch_first_flag=False)
    assert len(calls) == 1
    expected_contexts = torch.stack([source[:2].sum(0), source[2]], dim=1)
    torch.testing.assert_close(calls[0], expected_contexts.reshape(4, 4))


@pytest.mark.parametrize("with_mixing_loss", [False, True])
def test_mixer_preserves_memory_loss_and_adds_mixing_loss_once(with_mixing_loss):
    from tests.unit.test_attention_model_mixer import _mixture_mixing_config

    config = _mixer_config()
    if with_mixing_loss:
        config.mixing_model_config = _mixture_mixing_config(auxiliary_loss_weight=0.25)
    config.source_memory_config = AttentionSourceMemoryConfig(
        grouping_config=SumGroupingConfig(chunk_size=2)
    )
    model = config.build().eval()
    tokens = torch.randn(2, 3, 4)
    baseline = model(tokens, tokens, tokens)
    if with_mixing_loss:
        assert baseline[2] is not None and baseline[2] > 0
    else:
        assert baseline[2] is None
    memory_loss = tokens.new_tensor(3.0, requires_grad=True)

    def attach_loss(module, args, result):
        return result[0], result[1], memory_loss

    with model.source_memory.register_forward_hook(attach_loss):
        output, _, loss = model(tokens, tokens, tokens)
    torch.testing.assert_close(output, baseline[0])
    expected_loss = memory_loss + baseline[2] if with_mixing_loss else memory_loss
    torch.testing.assert_close(loss, expected_loss)
    loss.backward()
    torch.testing.assert_close(memory_loss.grad, torch.ones_like(memory_loss))


def test_memory_rejects_invalid_group_type_and_row_scope():
    from emperor.augmentations.adaptive_parameters import (
        AdaptiveParameterGroupingScopeOptions,
    )

    config = AttentionSourceMemoryConfig(embedding_dim=4)
    with pytest.raises(TypeError, match="concrete grouping_config"):
        config.build()
    config.grouping_config = SumGroupingConfig(
        chunk_size=2, scope=AdaptiveParameterGroupingScopeOptions.ROWS
    )
    with pytest.raises(ValueError, match="SEQUENCE scope"):
        config.build()


def test_memory_rejects_projection_with_wrong_chunk_count():
    from emperor.attention._runtime import (
        AttentionRuntimeLayout,
        MultiHeadAttentionInputs,
    )

    memory = AttentionSourceMemoryConfig(
        embedding_dim=4, grouping_config=SumGroupingConfig(chunk_size=2)
    ).build()
    source = torch.randn(3, 1, 4)
    projections = MultiHeadAttentionInputs(
        query=source,
        key=source,
        value=source,
        runtime_layout=AttentionRuntimeLayout(1, 3, 3),
    )
    with pytest.raises(ValueError, match="chunk count"):
        memory.append_to_projections(projections, source, source_length=3)


def test_mixer_rejects_invalid_memory_config_and_inconsistent_mask_device():
    with pytest.raises(TypeError, match="source_memory_config"):
        replace(_mixer_config(), source_memory_config=object()).build()
    model = _mixer_config().build()
    inputs = torch.ones(2, 3, 4)
    mask = torch.zeros(2, 3, dtype=torch.bool, device="meta")
    with pytest.raises(ValueError, match="device"):
        model(inputs, inputs, inputs, mask)


def test_mixer_rejects_soft_routing_inside_a_recurrent_stack():
    from tests.unit.test_attention_model_mixer import _recurrent_stack
    from tests.unit.test_expert_soft_moe import model_config

    recurrent = _recurrent_stack(3)
    recurrent.block_config = model_config()
    with pytest.raises(
        ValueError, match="requires a direct MixtureOfExpertsModelConfig"
    ):
        _mixer_config(mixing_model_config=recurrent).build()


def test_per_sample_token_visibility_is_repeated_for_each_memory_branch():
    from emperor.attention._memory.masking import GroupedMemoryMask
    from emperor.attention._runtime import (
        AttentionRuntimeLayout,
        MultiHeadAttentionInputs,
    )

    config = AttentionSourceMemoryConfig(
        grouping_config=SumGroupingConfig(chunk_size=2)
    )
    masks = GroupedMemoryMask(config, num_heads=1)
    source = torch.randn(5, 2, 4)
    token_mask = torch.zeros(2, 3, 3)
    token_mask[0, 0, 1] = -torch.inf
    token_mask[1, 1, 2] = -torch.inf
    inputs = MultiHeadAttentionInputs(
        query=source[:3],
        key=source,
        value=source,
        attention_mask=token_mask,
        runtime_layout=AttentionRuntimeLayout(2, 3, 5, source_extension_count=2),
    )
    explicit = torch.zeros(4, 3, 2)
    explicit[1, 2, 1] = -torch.inf
    result = masks.extend_masks(inputs, explicit)
    expected_memory = explicit.clone()
    expected_memory[:2, 0, 0] = -torch.inf
    expected_memory[2:, 1, 1] = -torch.inf
    torch.testing.assert_close(
        result.attention_mask[..., :3], token_mask.repeat_interleave(2, 0)
    )
    torch.testing.assert_close(result.attention_mask[..., 3:], expected_memory)
