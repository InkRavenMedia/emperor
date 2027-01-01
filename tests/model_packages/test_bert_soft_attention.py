"""Independent Soft MoE selection for BERT attention and feed-forward layers."""

import copy

import pytest
import torch

from emperor.attention import SoftMixtureAttentionConfig, SparseTopKAttentionConfig
from emperor.augmentations.adaptive_parameters import (
    AdaptiveLinearLayerConfig,
    CombinedDynamicDiagonalConfig,
    GeneratorDynamicBiasConfig,
    OuterProductDynamicWeightConfig,
)
from emperor.experts import SoftMixtureOfExpertsConfig, SoftMoERouterConfig
from emperor.neuron import NeuronCluster, NeuronSequenceRoutingOptions
from emperor.sampler import RouterConfig
from emperor.transformer import DisabledSelfAttentionConfig
from models.catalog import model_package
from tests.model_packages.test_bert_hierarchical_soft_moe import (
    BERT_PACKAGES,
    TOKEN_TEXTS,
    configuration,
    inputs,
)
from tests.model_packages.test_gpt_soft_attention import assert_causal_feed_forward
from tests.unit.test_expert_soft_moe import scoring_config

SOFT_ROUTER_TYPE = SoftMoERouterConfig().registry_owner()

EXPERT_BERT_PACKAGES = ("bert/expert_linear", "bert/expert_linear_adaptive")


def attention_routing_config():
    scoring_stack = scoring_config(layers=3)
    scoring_stack.layer_config.layer_model_config = None
    return SoftMixtureOfExpertsConfig(
        num_experts=3,
        slots_per_expert=2,
        router_config=RouterConfig(noisy_topk_flag=False, model_config=scoring_stack),
    )


def test_shared_adaptive_routers_inherit_expert_generators_with_independent_parameters():
    routing_config = attention_routing_config()
    original_routing_config = copy.deepcopy(routing_config)
    model_config = configuration(
        "bert/expert_linear_adaptive",
        hierarchical=False,
        attention_option=SoftMixtureAttentionConfig,
        attention_soft_moe_config=routing_config,
        attn_source_memory_flag=True,
        attn_source_memory_chunk_size=2,
        weight_option_flag=True,
        weight_option=OuterProductDynamicWeightConfig,
        bias_option_flag=True,
        bias_option=GeneratorDynamicBiasConfig,
        diagonal_option_flag=True,
        diagonal_option=CombinedDynamicDiagonalConfig,
        generator_depth=5,
        adaptive_generator_stack_num_layers=2,
    )
    model = (
        model_package("bert/expert_linear_adaptive").build_model(model_config).eval()
    )
    attention = next(
        module
        for module in model.modules()
        if isinstance(module, SoftMixtureAttentionConfig().registry_owner())
    )
    mixture_owners = [
        (attention.projector.soft_router, attention.projector.query_model[0]),
        *[
            (module.soft_router, module.expert_modules[0])
            for module in model.modules()
            if isinstance(module, SoftMixtureOfExpertsConfig().registry_owner())
        ],
    ]
    assert len(mixture_owners) >= 2
    for router, expert in mixture_owners:
        expert_linear_config = expert.cfg.layer_config.layer_model_config
        router_linear_config = (
            router.cfg.router_config.model_config.layer_config.layer_model_config
        )
        assert isinstance(router_linear_config, AdaptiveLinearLayerConfig)
        assert router_linear_config == expert_linear_config
        assert router_linear_config is not expert_linear_config
        assert {id(parameter) for parameter in router.parameters()}.isdisjoint(
            id(parameter) for parameter in expert.parameters()
        )
        assert router.router.model.layers[-1].model.output_dim == (
            router.num_experts * router.slots_per_expert
        )
        for layer in router.router.model.layers:
            assert isinstance(layer.model.cfg, AdaptiveLinearLayerConfig)
            assert layer.model.adaptive_behaviour.weight_model.generator_depth == 5
    logits, sentence_logits, loss = model(*inputs())
    total_loss = logits.square().mean() + sentence_logits.square().mean() + loss.sum()
    total_loss.backward()
    for router, _expert in mixture_owners:
        for layer in router.router.model.layers:
            for generator in (
                layer.model.adaptive_behaviour.weight_model,
                layer.model.adaptive_behaviour.bias_model,
                layer.model.adaptive_behaviour.diagonal_model,
            ):
                gradients = [
                    parameter.grad
                    for parameter in generator.parameters()
                    if parameter.grad is not None
                ]
                assert gradients and all(
                    torch.isfinite(gradient).all() for gradient in gradients
                )
                assert any(gradient.abs().sum() > 0 for gradient in gradients)
    assert routing_config == original_routing_config


@pytest.mark.parametrize("package_name", EXPERT_BERT_PACKAGES)
@pytest.mark.parametrize(
    "soft_attention,soft_feed_forward",
    [(False, False), (True, False), (False, True), (True, True)],
)
def test_attention_and_feed_forward_routing_are_independent(
    package_name, soft_attention, soft_feed_forward
):
    attention_config = None
    if soft_attention:
        attention_config = attention_routing_config()
    model_config = configuration(
        package_name,
        hierarchical=False,
        soft=soft_feed_forward,
        attention_option=SoftMixtureAttentionConfig
        if soft_attention
        else SparseTopKAttentionConfig,
        attention_soft_moe_config=attention_config,
    )
    package = model_package(package_name)
    model = package.build_model(model_config).eval()
    selected = (
        SoftMixtureAttentionConfig if soft_attention else SparseTopKAttentionConfig
    )
    attention = next(
        module
        for module in model.modules()
        if isinstance(module, selected().registry_owner())
    )
    assert (
        isinstance(getattr(attention.projector, "soft_router", None), SOFT_ROUTER_TYPE)
        == soft_attention
    )
    feed_forward_routers = [
        module
        for name, module in model.named_modules()
        if "feed_forward" in name and isinstance(module, SOFT_ROUTER_TYPE)
    ]
    assert bool(feed_forward_routers) == soft_feed_forward
    if soft_attention:
        attention_router = attention.projector.soft_router
        assert attention_router.num_experts == 3
        assert attention_router.router.model.cfg.output_dim == 6
        attention_parameters = {
            id(parameter) for parameter in attention_router.parameters()
        }
        for router in feed_forward_routers:
            assert router.num_experts == 2
            assert attention_parameters.isdisjoint(
                id(parameter) for parameter in router.parameters()
            )
        assert attention_config.router_config.model_config.output_dim is None
        assert attention_config.router_config.model_config.input_dim is None
    logits, sentence_logits, loss = model(*inputs())
    assert logits.shape == (2, 4, len(TOKEN_TEXTS))
    assert sentence_logits.shape == (2, 2)
    total_loss = logits.square().mean() + sentence_logits.square().mean() + loss.sum()
    total_loss.backward()
    assert torch.isfinite(total_loss)
    for module in model.modules():
        if isinstance(module, SOFT_ROUTER_TYPE):
            gradients = [
                parameter.grad
                for parameter in module.parameters()
                if parameter.grad is not None
            ]
            assert gradients and all(
                torch.isfinite(gradient).all() for gradient in gradients
            )
    if soft_attention:
        for projections in (
            attention.projector.query_model,
            attention.projector.output_model,
            attention.projector.key_model,
            attention.projector.value_model,
        ):
            assert any(
                parameter.grad is not None and parameter.grad.abs().sum() > 0
                for parameter in projections.parameters()
            )


@pytest.mark.parametrize("package_name", EXPERT_BERT_PACKAGES)
def test_soft_attention_composes_with_byte_embeddings_and_reasoning_growth(
    package_name,
):
    routing_config = attention_routing_config()
    model_config = configuration(
        package_name,
        attention_option=SoftMixtureAttentionConfig,
        attention_soft_moe_config=routing_config,
        recurrent_flag=True,
        recurrent_initial_iterations=2,
        recurrent_max_steps=3,
        recurrent_no_gradient_transition_count=0,
        recurrent_iteration_increment=1,
        recurrent_forward_calls_before_iteration_increment=2,
        recurrent_smooth_iteration_growth_flag=True,
    )
    package = model_package(package_name)
    model = package.build_model(model_config).eval()
    model.set_token_vocabulary(TOKEN_TEXTS)
    schedule = model.transformer.recurrent_iteration_schedule
    assert schedule.active_iterations == 2
    for _ in range(3):
        outputs = model(*inputs())
    assert schedule.active_iterations == 3
    total_loss = (
        outputs[0].square().mean() + outputs[1].square().mean() + outputs[2].sum()
    )
    total_loss.backward()
    assert torch.isfinite(total_loss)
    restored_config = copy.deepcopy(model_config)
    restored = package.build_model(restored_config).eval()
    restored.load_state_dict(model.state_dict(), strict=True)
    for original_output, restored_output in zip(
        model(*inputs()), restored(*inputs()), strict=True
    ):
        torch.testing.assert_close(original_output, restored_output)
    assert (
        restored.transformer.recurrent_iteration_schedule.snapshot()
        == schedule.snapshot()
    )


@pytest.mark.parametrize("package_name", EXPERT_BERT_PACKAGES)
def test_runtime_defaults_accept_attention_soft_moe_configuration(package_name):
    package = model_package(package_name)
    routing_config = attention_routing_config()
    assert (
        package.bind_runtime_defaults(
            {
                "attention_option": SoftMixtureAttentionConfig,
                "attention_soft_moe_config": routing_config,
            }
        )
        is not None
    )


@pytest.mark.parametrize("package_name", EXPERT_BERT_PACKAGES)
def test_bert_soft_attention_rejects_expert_key_value_configuration(package_name):
    routing_config = attention_routing_config()
    with pytest.raises(ValueError, match="expert key/value projections"):
        configuration(
            package_name,
            hierarchical=False,
            attention_option=SoftMixtureAttentionConfig,
            attention_soft_moe_config=routing_config,
            expert_attention_use_kv_expert_models_flag=True,
        )


@pytest.mark.parametrize("package_name", BERT_PACKAGES)
@pytest.mark.parametrize("wrapper", ["plain", "compressed", "clustered"])
def test_bert_without_self_attention_honors_causal_override(package_name, wrapper):
    torch.manual_seed(83)
    controls = {}
    if wrapper == "compressed":
        controls.update(
            recurrent_flag=True,
            recurrent_initial_iterations=2,
            recurrent_max_steps=2,
            recurrent_no_gradient_transition_count=0,
            recurrent_compression_slots=2,
        )
    elif wrapper == "clustered":
        controls.update(
            cluster_flag=True,
            cluster_routing_mode=NeuronSequenceRoutingOptions.SEQUENTIAL,
            cluster_x_axis_total_neurons=2,
        )
    config = configuration(
        package_name,
        hierarchical=False,
        attn_enabled_flag=False,
        attn_num_heads=3,
        causal_attention_mask_flag=True,
        **controls,
    )
    model = model_package(package_name).build_model(config).eval()
    if wrapper == "clustered":
        assert isinstance(model.transformer, NeuronCluster)
        assert len(model.transformer.cluster) == 2
    assert_causal_feed_forward(model)


@pytest.mark.parametrize("package_name", BERT_PACKAGES)
def test_bert_without_self_attention_keeps_bidirectional_routing_and_heads(
    package_name,
):
    torch.manual_seed(83)
    config = configuration(package_name, hierarchical=True, attn_enabled_flag=False)
    model = model_package(package_name).build_model(config).eval()
    model.set_token_vocabulary(TOKEN_TEXTS)
    assert not any("self_attention" in key for key in model.transformer.state_dict())
    assert any("self_attention" in key for key in model.token_embedding.state_dict())
    ids, mask, segments = inputs()
    mlm, nsp, loss = model(ids, mask, segments)
    assert mlm.shape == (2, 4, len(TOKEN_TEXTS))
    assert nsp.shape == (2, 2)
    assert torch.isfinite(mlm).all() and torch.isfinite(nsp).all()
    assert torch.isfinite(loss)
    changed = ids.clone()
    changed[:, -1] = 9
    other_mlm, other_nsp, _ = model(changed, mask, segments)
    assert not torch.allclose(mlm[0, 0], other_mlm[0, 0])
    torch.testing.assert_close(mlm[1, :-1], other_mlm[1, :-1])
    torch.testing.assert_close(nsp[1], other_nsp[1])


def test_masked_word_decoder_still_requires_attention_in_its_byte_template():
    from tests.support.hierarchical_embedding import embedding_config

    byte_encoder = embedding_config(output_dim=8)
    stack = byte_encoder.encoder_config.encoder_stack_config
    stack.layer_config.layer_model_config.attention_config = (
        DisabledSelfAttentionConfig(
            batch_first_flag=True, causal_attention_mask_flag=False
        )
    )
    with pytest.raises(ValueError, match="byte encoder"):
        configuration(
            "bert/expert_linear_adaptive",
            hierarchical_embedding_config=byte_encoder,
            hierarchical_masked_word_flag=True,
            attn_enabled_flag=False,
        )


@pytest.mark.parametrize("package_name", EXPERT_BERT_PACKAGES)
def test_bert_disabled_attention_rejects_expert_kv(package_name):
    with pytest.raises(ValueError, match="expert_attention_use_kv"):
        configuration(
            package_name,
            hierarchical=False,
            attn_enabled_flag=False,
            expert_attention_use_kv_expert_models_flag=True,
        )


@pytest.mark.parametrize("package_name", EXPERT_BERT_PACKAGES)
def test_bert_disabled_causal_attention_rejects_sparse_capacity(package_name):
    package = model_package(package_name)
    options = dict(
        hierarchical=False, soft=False, attn_enabled_flag=False, capacity_factor=0.5
    )
    with pytest.raises(ValueError, match="capacity_factor"):
        package.build_model(
            configuration(package_name, causal_attention_mask_flag=True, **options)
        )
    package.build_model(
        configuration(package_name, causal_attention_mask_flag=False, **options)
    )
