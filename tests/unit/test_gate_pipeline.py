from copy import deepcopy
from dataclasses import dataclass
from unittest.mock import Mock

import pytest
import torch
import torch.nn.functional as F

from emperor.compression import (
    CompressionAxisOptions,
    CompressionConfig,
    CompressionOptions,
)
from emperor.config import ConfigBase
from emperor.experts import (
    DenseMixtureOfExpertsConfig,
    MixtureOfExpertsLayerConfig,
    MixtureOfExpertsLayerState,
    MixtureOfExpertsModelConfig,
    SoftMixtureOfExpertsConfig,
)
from emperor.layers import (
    ActivationOptions,
    AdditiveResidualConfig,
    GatePlacementOptions,
    HierarchicalReasoningModelRecurrentConfig,
    LastLayerBiasOptions,
    Layer,
    LayerConfig,
    LayerGateOptions,
    LayerNormPositionOptions,
    LayerStackConfig,
    LayerState,
    MirroredLayerStack,
    MirroredLayerStackConfig,
    NormalizationOptions,
    ParallelGateConfig,
    RecurrentLayerConfig,
    SwiGLUGateConfig,
    TinyRecursiveModelRecurrentConfig,
)
from emperor.linears import LinearLayerConfig
from emperor.memory import MemoryPositionOptions, WeightedDynamicMemoryConfig
from emperor.sampler import RouterConfig
from emperor.transformer import FeedForwardConfig
from support.recurrent import RecordingBlockConfig, inner_thinking_config


def linear_layer(**kwargs):
    return LayerConfig(
        dropout_probability=0.0,
        layer_norm_position=LayerNormPositionOptions.DISABLED,
        layer_model_config=LinearLayerConfig(bias_flag=False),
        **kwargs,
    )


def gate(**kwargs):
    return SwiGLUGateConfig(
        model_config=LayerStackConfig(
            hidden_dim=4,
            num_layers=1,
            last_layer_bias_option=LastLayerBiasOptions.DEFAULT,
            apply_output_postprocessing_flag=False,
            layer_config=linear_layer(activation=ActivationOptions.DISABLED),
        ),
        **kwargs,
    )


def stack_config(*, shared=False, depth=1, **gate_options):
    selected = gate(**gate_options)
    return LayerStackConfig(
        input_dim=3,
        hidden_dim=4,
        output_dim=2,
        num_layers=depth,
        last_layer_bias_option=LastLayerBiasOptions.DEFAULT,
        apply_output_postprocessing_flag=False,
        shared_gate_config=selected if shared else None,
        layer_config=linear_layer(gate_config=None if shared else selected),
    )


def test_parallel_gate_shares_prepared_input_and_preserves_layer_state():
    cfg = linear_layer(input_dim=3, output_dim=4, gate_config=gate())
    cfg.layer_norm_position = LayerNormPositionOptions.BEFORE
    cfg.normalization = NormalizationOptions.RMS_NORM
    layer = cfg.build().double()
    x = torch.randn(4, 2, 3, dtype=torch.double).transpose(0, 1).requires_grad_()
    original_loss = torch.tensor(1.0)
    state = LayerState(hidden=x, loss=original_loss)
    assert layer(state) is state
    assert state.loss is original_loss
    branch = layer.pipeline.postprocessing.gate.model[0].model.weight_params
    source = layer.pipeline.normalization.module(x)
    expected = (source @ layer.model.weight_params) * F.silu(source @ branch)
    torch.testing.assert_close(state.hidden, expected)
    variables = (x, branch, layer.model.weight_params)
    torch.testing.assert_close(
        torch.autograd.grad(state.hidden.sum(), variables),
        torch.autograd.grad(expected.sum(), variables),
    )


def test_parallel_gate_sees_only_valid_rows():
    layer = linear_layer(input_dim=3, output_dim=4, gate_config=gate()).build()
    x = torch.randn(3, 3, requires_grad=True)
    x.data[1] = torch.nan
    mask = torch.tensor([[True], [False], [True]])
    result = Layer.run_model_from_hidden(layer, x, input_mask=mask)
    assert result.hidden.isfinite().all()
    assert result.hidden[1].count_nonzero() == 0
    result.hidden.sum().backward()
    assert x.grad[1].count_nonzero() == 0


def test_gate_override_retains_omitted_activation():
    template = linear_layer(input_dim=3, output_dim=4)
    layer = template.build(LayerConfig(gate_config=gate()))
    assert layer.cfg.activation is ActivationOptions.DISABLED
    assert template.gate_config is None
    assert template.activation is None


@pytest.mark.parametrize("position", list(MemoryPositionOptions))
def test_generic_gate_retains_activation_memory_dropout_and_residual_order(position):
    cfg = linear_layer(
        input_dim=3,
        output_dim=3,
        activation=ActivationOptions.GELU,
        gate_config=ParallelGateConfig(
            model_config=gate().model_config,
            activation=ActivationOptions.SILU,
            option=LayerGateOptions.ADDITION,
        ),
        residual_config=AdditiveResidualConfig(),
        memory_config=WeightedDynamicMemoryConfig(
            memory_position_option=position,
            model_config=gate().model_config,
        ),
    )
    cfg.layer_norm_position = LayerNormPositionOptions.DEFAULT
    cfg.dropout_probability = 1.0
    layer = cfg.build().eval()
    x = torch.randn(4, 3)
    memory = layer.pipeline.memory.model
    source = memory(x) if position == MemoryPositionOptions.BEFORE_AFFINE else x
    hidden = source @ layer.model.weight_params
    if position == MemoryPositionOptions.AFTER_AFFINE:
        hidden = memory(hidden)
    branch = layer.pipeline.postprocessing.gate.model[0].model.weight_params
    expected = (
        x
        + F.gelu(layer.pipeline.normalization.module(hidden))
        + F.silu(source @ branch)
    )
    torch.testing.assert_close(layer.forward_hidden(x), expected)
    layer.train()
    torch.testing.assert_close(layer.forward_hidden(x), x)


@pytest.mark.parametrize("shared", [False, True])
@pytest.mark.parametrize("depth", [1, 3])
def test_feed_forward_gate_targets_last_expansion_only(shared, depth):
    template = stack_config(shared=shared, depth=depth)
    template.layer_config.activation = ActivationOptions.GELU
    template.layer_config.use_gate_defaults()
    original = deepcopy(template)
    ffn = FeedForwardConfig(input_dim=3, output_dim=2, stack_config=template).build()
    assert template == original
    layers = ffn.model.layers
    assert len(layers) == 2 * depth
    for index, layer in enumerate(layers):
        selected = index == depth - 1
        assert (layer.pipeline.postprocessing.gate is not None) == selected
        if selected:
            installed = layer.pipeline.postprocessing.gate
            assert installed.placement is GatePlacementOptions.EXPANSION
            assert installed.shared is shared
        expected = (
            ActivationOptions.DISABLED
            if selected or index == len(layers) - 1
            else ActivationOptions.GELU
        )
        assert layer.pipeline.postprocessing.activation_function is expected
    x = torch.randn(3, 5, 3)
    y = x
    for index, layer in enumerate(layers):
        value = y @ layer.model.weight_params
        if index == depth - 1:
            branch = layer.pipeline.postprocessing.gate.model[0].model
            y = value * F.silu(y @ branch.weight_params)
        else:
            y = value if index == len(layers) - 1 else F.gelu(value)
    torch.testing.assert_close(ffn(x)[0], y)


def test_parallel_gates_remain_on_rectangular_ordinary_layers_and_final_layer():
    cfg = stack_config(depth=3)
    model = cfg.build()
    assert [
        tuple(layer.pipeline.postprocessing.gate.model[0].model.weight_params.shape)
        for layer in model
    ] == [(3, 4), (4, 4), (4, 2)]
    assert model.forward_hidden(torch.randn(5, 3)).shape == (5, 2)


def test_shared_gate_binds_once_and_rejects_mismatched_inputs_before_initialization():
    cfg = stack_config(shared=True, depth=2)
    cfg.output_dim = 4
    random_state = torch.get_rng_state()
    with pytest.raises(ValueError, match="shared_gate_config"):
        cfg.build()
    assert torch.equal(torch.get_rng_state(), random_state)
    cfg.input_dim = 4
    model = cfg.build()
    assert (
        model[0].pipeline.postprocessing.gate is model[1].pipeline.postprocessing.gate
    )


def test_expansion_placement_is_invalid_on_ordinary_stack():
    cfg = stack_config(placement=GatePlacementOptions.EXPANSION)
    with pytest.raises(ValueError, match="EXPANSION"):
        cfg.build()


@pytest.mark.parametrize("shared", [True, False])
def test_direct_mirrored_stack_resolves_standard_template_like_feed_forward(shared):
    template = stack_config(
        shared=shared, depth=2, placement=GatePlacementOptions.EXPANSION
    )
    model = MirroredLayerStack(template)
    assert [layer.pipeline.postprocessing.gate is not None for layer in model] == [
        False,
        True,
        False,
        False,
    ]


def test_gates_reject_misaligned_rows_before_initializing_parameters():
    cfg = stack_config()
    cfg.layer_config = MixtureOfExpertsLayerConfig(
        gate_config=gate(),
        layer_model_config=DenseMixtureOfExpertsConfig(
            num_experts=2, compute_expert_mixture_flag=False
        ),
    )
    state = torch.get_rng_state()
    with pytest.raises(ValueError, match="one output row per input row"):
        cfg.build()
    assert torch.equal(state, torch.get_rng_state())


@pytest.mark.parametrize("shared", [True, False])
def test_stack_and_layer_compression_bind_to_the_processing_width(shared):
    cfg = stack_config(shared=shared, depth=2)
    cfg.input_dim = cfg.output_dim = cfg.hidden_dim = 9
    cfg.compression_config = CompressionConfig(
        axis=CompressionAxisOptions.FEATURE, max_slots=5
    )
    cfg.layer_config.compression_config = CompressionConfig(
        axis=CompressionAxisOptions.FEATURE, max_slots=3
    )
    stack = cfg.build()
    for layer in stack:
        assert layer.model.weight_params.shape == (3, 3)
        installed = layer.pipeline.postprocessing.gate
        assert installed.model[0].model.weight_params.shape == (5, 5)
        assert installed.placement is GatePlacementOptions.ALL
    x = torch.randn(4, 9, requires_grad=True)
    y = stack.forward_hidden(x)
    assert y.shape == x.shape
    y.sum().backward()
    assert all(param.grad is not None for param in stack.parameters())


def test_rectangular_token_projection_retains_its_gate():
    projection = stack_config()
    compressor = CompressionConfig(
        option=CompressionOptions.TOKEN_MIXER,
        compression_model_config=projection,
        input_dim=5,
        sequence_length=7,
        max_slots=3,
    ).build()
    layer = compressor.compression_model[0]
    weights = layer.pipeline.postprocessing.gate.model[0].model.weight_params
    assert weights.shape == (7, 3)
    x = torch.randn(2, 7, 5)
    result = compressor(torch.nn.Identity(), LayerState(hidden=x))
    result.hidden.sum().backward()
    assert weights.grad.count_nonzero()


@pytest.mark.parametrize(
    "activation", [ActivationOptions.DISABLED, None, ActivationOptions.GELU]
)
def test_final_layer_overrides_cannot_hide_owned_activation(activation):
    cfg = stack_config()
    cfg.layer_config = linear_layer(activation=activation, gate_config=gate())
    with pytest.raises(ValueError, match="activation"):
        cfg.build()


def test_explicit_all_placement_on_mirrored_stack():
    cfg = stack_config(placement=GatePlacementOptions.ALL)
    model = MirroredLayerStackConfig(
        input_dim=3,
        output_dim=2,
        hidden_dim=4,
        num_layers=1,
        last_layer_bias_option=cfg.last_layer_bias_option,
        apply_output_postprocessing_flag=False,
        layer_config=cfg.layer_config,
    ).build()
    assert all(layer.pipeline.postprocessing.gate is not None for layer in model)
    assert all(
        layer.pipeline.postprocessing.gate.placement is GatePlacementOptions.ALL
        for layer in model
    )


def soft_ffn_config(*, shared=False):
    template = stack_config(shared=shared, placement=GatePlacementOptions.EXPANSION)
    template.layer_config = MixtureOfExpertsLayerConfig(
        gate_config=template.layer_config.gate_config,
        dropout_probability=0.0,
        layer_norm_position=LayerNormPositionOptions.DISABLED,
        layer_model_config=SoftMixtureOfExpertsConfig(
            num_experts=2,
            slots_per_expert=2,
            expert_model_config=gate().model_config,
            router_config=RouterConfig(
                noisy_topk_flag=False, model_config=gate().model_config
            ),
        ),
    )
    return FeedForwardConfig(
        input_dim=3,
        output_dim=2,
        stack_config=MixtureOfExpertsModelConfig(
            input_dim=3, output_dim=2, stack_config=template
        ),
    )


@pytest.mark.parametrize("causal", [True, False])
@pytest.mark.parametrize("shared", [True, False])
def test_soft_moe_gate_matches_two_routed_stages_and_preserves_masks(causal, shared):
    model = soft_ffn_config(shared=shared).build().double()
    first, second = model.model.expert_stack
    gate_weight = first.pipeline.postprocessing.gate.model[0].model.weight_params
    assert second.pipeline.postprocessing.gate is None
    mask = torch.tensor([[False, True, False, False], [True, True, True, True]])
    active = ~mask.unsqueeze(-1)
    x = torch.randn(2, 4, 3, dtype=torch.double).masked_fill(~active, torch.nan)
    x.requires_grad_()
    actual, loss = model(
        x.transpose(0, 1),
        padding_mask=mask,
        batch_first=False,
        causal_prefix_flag=causal,
    )
    tokens = x.masked_fill(~active, 0)
    h, _, first_loss = first.model(tokens, skip_mask=active, causal_prefix_flag=causal)
    y = (h * F.silu(tokens @ gate_weight)).masked_fill(~active, 0)
    expected, _, second_loss = second.model(
        y, skip_mask=active, causal_prefix_flag=causal
    )
    torch.testing.assert_close(actual.transpose(0, 1), expected)
    torch.testing.assert_close(loss, first_loss + second_loss)
    variables = (
        x,
        gate_weight,
        next(first.model.parameters()),
        next(second.model.parameters()),
    )
    grads = torch.autograd.grad(actual.sum(), variables)
    torch.testing.assert_close(grads, torch.autograd.grad(expected.sum(), variables))
    assert grads[0][mask].count_nonzero() == 0
    assert grads[1].count_nonzero()
    if causal:
        changed = x.detach().clone()
        changed[:, -1] += 10
        result, _ = model(
            changed, padding_mask=mask, batch_first=True, causal_prefix_flag=True
        )
        torch.testing.assert_close(result[:, :-1], expected[:, :-1])


def test_soft_moe_reapplies_inactive_mask_after_additive_gate():
    cfg = soft_ffn_config()
    layer = cfg.stack_config.stack_config.layer_config
    layer.activation = ActivationOptions.GELU
    branch = gate().model_config
    branch.layer_config.layer_model_config.bias_flag = True
    layer.gate_config = ParallelGateConfig(
        model_config=branch, option=LayerGateOptions.ADDITION
    )
    first = cfg.build().model.expert_stack[0]
    with torch.no_grad():
        first.pipeline.postprocessing.gate.model[0].model.bias_params.fill_(3)
    mask = torch.tensor([[[True], [False]]])
    state = MixtureOfExpertsLayerState(hidden=torch.randn(1, 2, 3), skip_mask=mask)
    first(state)
    assert state.hidden[:, 1].count_nonzero() == 0


@dataclass
class CustomProjectionConfig(ConfigBase):
    row_independent: bool | None = None
    input_dim: int | None = None
    output_dim: int | None = None

    def build(self):
        return torch.nn.Linear(self.input_dim, self.output_dim, bias=False)


@pytest.mark.parametrize("declared", [None, False, 1, "true"])
def test_soft_moe_requires_explicit_row_independence_for_custom_gates(declared):
    cfg = soft_ffn_config()
    branch = CustomProjectionConfig(row_independent=declared)
    cfg.stack_config.stack_config.layer_config.gate_config.model_config = branch
    with pytest.raises(ValueError, match="row_independent=True"):
        cfg.build()
    SwiGLUGateConfig(model_config=branch).build_for(3, 4)


@pytest.mark.parametrize("kind", ["linear", "adaptive", "layer", "stack", "custom"])
def test_soft_moe_row_independent_gate_preserves_causal_prefix(kind):
    from emperor.augmentations.adaptive_parameters import (
        AdaptiveLinearLayerConfig,
        AdaptiveParameterAugmentationConfig,
        OuterProductDynamicWeightConfig,
    )

    cfg = soft_ffn_config(shared=True)
    if kind == "custom":
        branch = CustomProjectionConfig(row_independent=True)
    elif kind == "adaptive":
        branch = AdaptiveLinearLayerConfig(
            bias_flag=False,
            adaptive_augmentation_config=AdaptiveParameterAugmentationConfig(
                weight_config=OuterProductDynamicWeightConfig(
                    share_generator_flag=False,
                    generator_depth=2,
                    model_config=gate().model_config,
                )
            ),
        )
    elif kind == "layer":
        branch = linear_layer(activation=ActivationOptions.TANH)
    elif kind == "stack":
        branch = gate().model_config
        branch.apply_output_postprocessing_flag = True
        branch.layer_config.activation = ActivationOptions.TANH
    else:
        branch = LinearLayerConfig(bias_flag=False)
    cfg.stack_config.stack_config.shared_gate_config.model_config = branch
    model = cfg.build().eval()
    x = torch.randn(2, 4, 3, requires_grad=True)
    y, _ = model(x, batch_first=True, causal_prefix_flag=True)
    y[:, :-1].sum().backward()
    assert x.grad[:, -1].count_nonzero() == 0
    projection = model.model.expert_stack[0].pipeline.postprocessing.gate.model
    assert all(parameter.grad is not None for parameter in projection.parameters())


@pytest.mark.parametrize("site", ["expert", "scorer", "all", "non_mirrored"])
def test_soft_moe_only_allows_an_outer_expansion_gate(site):
    cfg = soft_ffn_config()
    outer = cfg.stack_config.stack_config.layer_config
    leaf = outer.layer_model_config
    if site == "expert":
        leaf.expert_model_config.layer_config.gate_config = gate()
    elif site == "scorer":
        leaf.router_config.model_config.layer_config.gate_config = gate()
    elif site == "all":
        outer.gate_config.placement = GatePlacementOptions.ALL
    else:
        outer.gate_config.placement = None
        cfg = cfg.stack_config
    with pytest.raises(
        ValueError, match="Soft MoE does not support context controllers"
    ):
        cfg.build()


def recurrent_config(variant):
    common = dict(
        input_dim=2,
        output_dim=2,
        recurrent_layer_norm_position=LayerNormPositionOptions.DISABLED,
        recurrent_normalization=NormalizationOptions.LAYER_NORM,
        gate_config=gate(),
        initial_iterations=1,
        iteration_increment=1,
        forward_calls_before_iteration_increment=1,
    )
    if variant == "standard":
        return RecurrentLayerConfig(
            **common, max_steps=1, block_config=RecordingBlockConfig()
        )
    if variant == "inner":
        return inner_thinking_config(**common, max_steps=1)
    if variant == "tiny":
        return TinyRecursiveModelRecurrentConfig(
            **common,
            block_config=RecordingBlockConfig(),
            latent_updates_per_answer_update=1,
            answer_update_count=1,
            initialization_standard_deviation=0.0,
        )
    return HierarchicalReasoningModelRecurrentConfig(
        **common,
        high_block_config=RecordingBlockConfig(),
        low_block_config=RecordingBlockConfig(),
        high_cycles=1,
        low_cycles=1,
        initialization_standard_deviation=0.0,
    )


@pytest.mark.parametrize("variant", ["standard", "inner", "tiny", "hierarchical"])
def test_outer_recurrent_gate_uses_answer_or_high_input_and_restores_state(variant):
    cfg = recurrent_config(variant)
    model = cfg.build().eval()
    gate_module = model.step.pipeline.postprocessing.gate
    branch = gate_module.model[0].model
    block = (
        model.step.high_model if variant == "hierarchical" else model.step.block_model
    )
    with torch.no_grad():
        block.scale.fill_(2.0)
    x = torch.randn(2, 3, 2)
    observe = Mock(return_value=None)
    with gate_module.register_forward_hook(observe):
        result = model(LayerState(hidden=x))
    observe.assert_called_once()
    source = block.calls[-1].hidden
    torch.testing.assert_close(
        result.hidden, (source * 2.0) * F.silu(source @ branch.weight_params)
    )
    result.hidden.sum().backward()
    assert branch.weight_params.grad.count_nonzero()
    restored = cfg.build().eval()
    restored.load_state_dict(model.state_dict(), strict=True)
    torch.testing.assert_close(restored(LayerState(hidden=x)).hidden, result.hidden)


@pytest.mark.parametrize("variant", ["standard", "inner"])
def test_recurrent_parallel_gate_sees_full_prepared_source_after_token_selection(
    variant,
):
    cfg = recurrent_config(variant)
    cfg.max_steps = cfg.initial_iterations = 2
    cfg.reinject_original_hidden_flag = True
    model = cfg.build().eval()
    gate_module = model.step.pipeline.postprocessing.gate
    observe = Mock(return_value=None)
    x = torch.randn(2, 4, 2)
    with gate_module.register_forward_hook(observe, with_kwargs=True):
        model(LayerState(hidden=x))
    assert observe.call_count == 2
    first, second = observe.call_args_list
    torch.testing.assert_close(first.args[2]["source"], x * 2)
    torch.testing.assert_close(second.args[2]["source"], first.args[3] + x)
    expected_rows = 2 if variant == "inner" else 4
    assert model.step.block_model.calls[-1].hidden.shape[-2] == expected_rows


@pytest.mark.parametrize("variant", ["standard", "inner", "tiny", "hierarchical"])
def test_recurrent_gate_validation_precedes_parameter_initialization(variant):
    cfg = recurrent_config(variant)
    cfg.gate_config.input_dim = 9
    random_state = torch.get_rng_state()
    with pytest.raises(ValueError, match="input_dim"):
        cfg.build()
    assert torch.equal(torch.get_rng_state(), random_state)
