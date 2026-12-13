"""One attention invocation owns all its routing and loss contributions."""

from dataclasses import replace

import pytest
import torch

from emperor.attention import (
    IndependentAttentionConfig,
    SelfAttentionConfig,
    SelfAttentionProjectionStrategy,
    SparseTopKAttentionConfig,
)
from support.attention import build_attention_config
from tests.unit.test_attention_soft_moe import attention_config as soft_attention_config


def attention_layer(variant):
    if variant == "soft":
        return soft_attention_config().build().eval()

    config_type = {
        "self": SelfAttentionConfig,
        "independent": IndependentAttentionConfig,
        "sparse": SparseTopKAttentionConfig,
        "sparse_kv": SparseTopKAttentionConfig,
    }[variant]
    config = build_attention_config(
        config_type,
        batch_size=2,
        batch_first_flag=True,
        num_heads=2,
        embedding_dim=8,
        target_sequence_length=5,
        source_sequence_length=5,
        experts_num_experts=4,
        experts_top_k=2,
        use_kv_expert_models_flag=variant == "sparse_kv",
        self_attention_projection_strategy=SelfAttentionProjectionStrategy.SEPARATE,
    )
    return config.build().eval()


def loss_from_query(_module, _args, state):
    return replace(state, loss=state.hidden.square().mean())


def fail_inner_projection(_module, _args):
    raise RuntimeError("interrupted key projection")


@pytest.mark.parametrize(
    "variant", ["sparse", "sparse_kv", "soft", "self", "independent"]
)
@pytest.mark.parametrize("interrupt_inner", [False, True])
def test_nested_projection_preserves_outer_outputs_loss_and_gradients(
    variant, interrupt_inner
):
    torch.manual_seed(27)
    layer = attention_layer(variant)
    outer = torch.randn(2, 5, 8, requires_grad=True)
    inner = torch.randn(2, 3, 8, requires_grad=True)
    query = layer.projector.query_model
    if variant == "soft":
        query = query[0]
    if variant in ("self", "independent", "soft"):
        query.register_forward_hook(loss_from_query)

    expected_outer = layer(outer, outer, outer)
    expected_inner = layer(inner, inner, inner)
    expected_grad = torch.autograd.grad(
        expected_outer[0].sum() + expected_outer[2], outer
    )[0]
    nested = []

    def call_inner(key, _args):
        hook.remove()
        if interrupt_inner:
            with key.register_forward_pre_hook(fail_inner_projection):
                with pytest.raises(RuntimeError, match="interrupted key projection"):
                    layer(inner, inner, inner)
        else:
            nested.append(layer(inner, inner, inner))

    with layer.projector.key_model.register_forward_pre_hook(call_inner) as hook:
        actual = layer(outer, outer, outer)

    torch.testing.assert_close(actual, expected_outer)
    if not interrupt_inner:
        torch.testing.assert_close(nested[0], expected_inner)
    actual_grad, inner_grad = torch.autograd.grad(
        actual[0].sum() + actual[2], (outer, inner), allow_unused=True
    )
    torch.testing.assert_close(actual_grad, expected_grad)
    assert inner_grad is None
    torch.testing.assert_close(layer(outer, outer, outer), expected_outer)


def test_nested_router_call_keeps_the_scoring_loss_of_each_forward():
    layer = attention_layer("soft")
    outer = torch.randn(2, 5, 8, requires_grad=True)
    inner = torch.randn(2, 3, 8, requires_grad=True)
    router = layer.projector.soft_router
    router.router.register_forward_hook(loss_from_query)
    outer_baseline = layer(outer, outer, outer)
    inner_baseline = layer(inner, inner, inner)
    inner_losses = []

    def call_inner(_router, _args, _result):
        hook.remove()
        inner_losses.append(layer(inner, inner, inner)[2])

    with router.register_forward_hook(call_inner) as hook:
        actual = layer(outer, outer, outer)
    torch.testing.assert_close(actual, outer_baseline)
    torch.testing.assert_close(inner_losses[0], inner_baseline[2])
    outer_grad, inner_grad = torch.autograd.grad(
        actual[2], (outer, inner), allow_unused=True
    )
    assert outer_grad.abs().sum() > 0
    assert inner_grad is None
