"""One compressed ViT nucleus, with independently routed feedforward projections."""

from contextlib import ExitStack

import torch

from emperor.augmentations.adaptive_parameters import MatrixWeightsMixtureConfig
from emperor.layers import ActivationOptions, LayerNormPositionOptions
from emperor.transformer import TransformerEncoderLayerState
from models.catalog import model_package

PACKAGE = model_package("vit/expert_linear_adaptive")

CORE = dict(
    attn_enabled_flag=False,
    recurrent_flag=False,
    stack_num_layers=1,
    ff_num_layers=1,
    ff_stack_hidden_dim=32,
    expert_stack_num_layers=1,
    expert_option="SoftMixtureOfExpertsConfig",
    soft_moe_num_experts=6,
    soft_moe_slots_per_expert=4,
    soft_moe_scoring_num_layers=2,
    soft_moe_scoring_hidden_dim=32,
    weight_option_flag=True,
    weight_option="MatrixWeightsMixtureConfig",
)
REGIONS = {
    "models": {
        "coreFF": CORE,
        "outer": {
            "extends": "coreFF",
            "attn_enabled_flag": True,
            "attention_option": "SelfAttentionConfig",
        },
    },
    "core": "coreFF",
    "default": "outer",
}


def _classifier():
    values = dict(
        input_dim=3072,
        batch_size=2,
        hidden_dim=32,
        image_height=32,
        input_channels=3,
        image_patch_size=5,
        image_patch_stride=3,
        image_patch_embedding="LINEAR",
        stack_num_layers=1,
        stack_dropout_probability=0.0,
        layer_norm_position="AFTER",
        attn_source_memory_flag=False,
        attention_option="SelfAttentionConfig",
        ff_stack_activation="GELU",
        ff_stack_layer_norm_position="DISABLED",
        ff_stack_apply_output_postprocessing_flag=False,
        sequence_expansion_flag=False,
        ff_recurrent_flag=False,
        expert_recurrent_flag=False,
        weight_option_flag=True,
        weight_option="MatrixWeightsMixtureConfig",
        weight_mixture_num_experts=4,
        cluster_flag=True,
        cluster_routing_mode="LEARNED",
        cluster_adaptive_router_flag=False,
        cluster_x_axis_total_neurons=15,
        cluster_y_axis_total_neurons=15,
        cluster_z_axis_total_neurons=1,
        cluster_initial_x_axis_total_neurons=3,
        cluster_initial_y_axis_total_neurons=3,
        cluster_initial_z_axis_total_neurons=1,
        cluster_nucleus_compression_flag=True,
        cluster_nucleus_compression_option="TOKEN_MIXER",
        cluster_nucleus_compression_slots=32,
        cluster_nucleus_compression_restoration_option="DECOMPRESS",
        cluster_regions=REGIONS,
    )
    config = PACKAGE.build_configuration(
        config_overrides=PACKAGE.runtime_defaults_spec.parse_overrides(values)
    )
    assert config.sequence_length == 101
    return PACKAGE.build_model(config).eval()


def _routers(site):
    (block,) = site.nucleus.model
    layer = block.model
    assert layer.self_attention_layer is layer.self_attention_model is None
    assert not any("self_attention" in key for key in layer.state_dict())
    wrapper = layer.feed_forward_layer
    assert wrapper.cfg.layer_norm_position is LayerNormPositionOptions.AFTER
    assert wrapper.pipeline.residual.connection is not None
    assert wrapper.pipeline.normalization.module is not None
    stack = layer.feed_forward_model.model.expert_stack
    assert not stack.cfg.apply_output_postprocessing_flag
    assert [stage.cfg.activation for stage in stack] == [
        ActivationOptions.GELU,
        ActivationOptions.DISABLED,
    ]
    routers = []
    for stage in stack:
        assert stage.cfg.layer_norm_position is LayerNormPositionOptions.DISABLED
        router = stage.model.soft_router
        assert (router.num_experts, router.slots_per_expert, router.num_slots) == (
            6,
            4,
            24,
        )
        assert not router.grouping_flag
        assert (
            len(router.router.model) == 2 and router.router.model.cfg.hidden_dim == 32
        )
        assert len(stage.model.expert_modules) == 6
        for expert in stage.model.expert_modules:
            (projection,) = expert
            bank = projection.model.adaptive_behaviour.weight_model
            assert isinstance(bank.cfg, MatrixWeightsMixtureConfig)
            assert bank.parameter_bank.shape == (4, 32, 32)
        routers.append(router)
    return routers


def test_compressed_core_uses_two_separate_routers_and_one_ffn_join_per_site():
    torch.manual_seed(213)
    model = _classifier()
    cluster = model.transformer
    assert set(cluster.cluster) == {
        f"neuron_{x}_{y}_1" for x in range(7, 10) for y in range(7, 10)
    }
    routers = [router for site in cluster.cluster.values() for router in _routers(site)]
    assert len(set(routers)) == len({r.router.model for r in routers}) == 18

    site = cluster.cluster["neuron_8_8_1"]
    compressor = site.sequence_compressor
    assert compressor.option.name == "TOKEN_MIXER"
    assert compressor.cfg.restoration_option.name == "DECOMPRESS"
    for network in (compressor.compression_model, compressor.decompression_model):
        assert isinstance(
            network[0].model.adaptive_behaviour.weight_model.cfg,
            MatrixWeightsMixtureConfig,
        )
    layer = site.nucleus.model[0].model
    first, second = _routers(site)
    calls = []

    def record(module, args):
        value = args[0]
        hidden = value if torch.is_tensor(value) else value.hidden
        calls.append((module, tuple(hidden.shape)))

    probe = torch.randn(2, 101, 32, requires_grad=True)
    observed = [
        site.nucleus,
        layer.feed_forward_layer,
        first,
        second,
        layer.feed_forward_layer.pipeline.normalization.module,
    ]
    with ExitStack() as hooks:
        for module in observed:
            hooks.enter_context(module.register_forward_pre_hook(record))
        result = site.process_sequence_nucleus(
            TransformerEncoderLayerState(hidden=probe)
        )
    assert calls == [(module, (2, 32, 32)) for module in observed]
    assert result.hidden.shape == probe.shape and result.hidden.isfinite().all()
    assert result.loss.ndim == 0 and result.loss.isfinite()
    gradients = torch.autograd.grad(
        (result.hidden * torch.randn_like(probe)).mean(),
        (probe, first.scale, second.scale),
    )
    assert all(grad.isfinite().all() and grad.any() for grad in gradients)

    # Construct one neighbour explicitly. Capacity alone does not populate any ring.
    outer = cluster.initialize_neuron(10, 8, 1).eval()
    attention = outer.nucleus.model[0].model.self_attention_model
    assert attention is not None
    calls.clear()
    with (
        torch.no_grad(),
        attention.register_forward_hook(lambda module, *_: calls.append(module)),
    ):
        restored = outer.process_sequence_nucleus(
            TransformerEncoderLayerState(hidden=probe)
        )
    assert calls == [attention]
    assert restored.hidden.shape == probe.shape and restored.hidden.isfinite().all()
