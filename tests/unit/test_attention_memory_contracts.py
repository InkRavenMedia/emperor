"""Cross-owner contracts for chunked attention sources and token mixing."""

from dataclasses import replace

import pytest
import torch

from emperor.attention import AttentionSourceMemoryConfig, FourierMixerConfig
from emperor.attention._memory.masking import GroupedMemoryMask
from emperor.attention._runtime import (
    AttentionRuntimeLayout,
    MultiHeadAttentionInputs,
)
from emperor.augmentations.adaptive_parameters import (
    AttentionGroupingConfig,
    MeanStdGroupingConfig,
    SumGroupingConfig,
)
from emperor.layers import AdditiveResidualConfig, LayerConfig
from emperor.linears import LinearLayer, LinearLayerConfig
from tests.support.attention import make_projection_model_config
from tests.unit.test_attention_adaptive_grouping import (
    grouped_weight_projection_model_config,
)
from tests.unit.test_attention_model_mixer import _mixer_config
from tests.unit.test_attention_source_memory import attention_config


@pytest.mark.parametrize("parent", [attention_config, _mixer_config])
@pytest.mark.parametrize(
    "generator, error, message",
    [
        (
            object(),
            TypeError,
            r"^Attention memory model_config must be a ConfigBase\.$",
        ),
        (
            grouped_weight_projection_model_config(),
            ValueError,
            r"^Attention memory models require independent rows; adaptive parameter grouping is unsupported",
        ),
        (
            LayerConfig(layer_model_config=attention_config()),
            ValueError,
            r"^Attention memory generators and grouping models must preserve independent rows; .*mix contexts\.$",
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


@pytest.mark.parametrize("role", ["generator", "scorer"])
def test_memory_identifies_the_exact_child_that_mixes_tokens(role):
    child = LayerConfig(layer_model_config=FourierMixerConfig())
    config = AttentionSourceMemoryConfig(
        embedding_dim=4, grouping_config=SumGroupingConfig(chunk_size=2)
    )
    if role == "scorer":
        config.grouping_config = AttentionGroupingConfig(
            chunk_size=2, model_config=child
        )
        path = "source_memory_config.grouping_config.model_config"
    else:
        config.model_config = child
        path = "source_memory_config.model_config"
    rng = torch.random.get_rng_state()
    with pytest.raises(ValueError) as error:
        config.build()
    assert str(error.value).startswith(
        f"{path}.layer_model_config cannot mix sequences"
    )
    assert torch.equal(torch.random.get_rng_state(), rng)


@pytest.mark.parametrize(
    "grouping, inputs, outputs",
    [(AttentionGroupingConfig, 4, 1), (MeanStdGroupingConfig, 8, 4)],
)
def test_grouping_reports_actual_bound_dimensions_before_building_residuals(
    grouping, inputs, outputs
):
    scorer = make_projection_model_config().layer_config
    scorer.residual_config = AdditiveResidualConfig()
    config = AttentionSourceMemoryConfig(
        embedding_dim=4, grouping_config=grouping(chunk_size=2, model_config=scorer)
    )
    before = torch.random.get_rng_state()
    with pytest.raises(
        ValueError,
        match=f"AdditiveResidualConfig, got input_dim={inputs} and output_dim={outputs}",
    ):
        config.build()
    assert torch.equal(before, torch.random.get_rng_state())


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


def test_grouping_cannot_drop_a_zero_weight_controller_loss():
    from tests.unit.test_halting import stick_config

    scorer = make_projection_model_config(2, 1, False)
    scorer.shared_halting_config = stick_config(1, ponder_cost_weight=0.0)
    memory = AttentionSourceMemoryConfig(
        embedding_dim=1,
        grouping_config=AttentionGroupingConfig(chunk_size=2, model_config=scorer),
    )
    # Even a zero-weight controller produces a loss tensor. A grouping
    # model has only a summary output and would fail at its first call.
    before = torch.random.get_rng_state()
    with pytest.raises(
        ValueError,
        match=r"^source_memory_config\.grouping_config\.model_config\.shared_halting_config cannot carry an auxiliary loss",
    ):
        memory.build()
    assert torch.equal(before, torch.random.get_rng_state())


def _parametric_memory_child(inputs, outputs, *, penalty=0.0, stacked=False):
    from emperor.layers import ActivationOptions, LayerNormPositionOptions
    from emperor.parametric import ParametricLayerHandlerConfig
    from tests.unit.test_parametric_behavioral_contracts import _parametric_config

    leaf = _parametric_config(
        input_dim=inputs, output_dim=outputs, top_k=2, num_experts=3
    )
    leaf.sampler_config.zero_centred_loss_weight = penalty
    scorer = ParametricLayerHandlerConfig(
        activation=ActivationOptions.DISABLED,
        dropout_probability=0.0,
        layer_norm_position=LayerNormPositionOptions.DISABLED,
        layer_model_config=leaf,
    )
    if not stacked:
        return scorer
    stack = make_projection_model_config()
    stack.layer_config = scorer
    return stack


def test_grouping_cannot_drop_a_nested_sampler_penalty():
    scorer = _parametric_memory_child(4, 1, penalty=0.25)
    config = AttentionSourceMemoryConfig(
        embedding_dim=4,
        grouping_config=AttentionGroupingConfig(chunk_size=2, model_config=scorer),
    )
    before = torch.random.get_rng_state()
    with pytest.raises(
        ValueError,
        match=r"layer_model_config\.sampler_config cannot carry an auxiliary loss",
    ):
        config.build()
    assert torch.equal(before, torch.random.get_rng_state())


@pytest.mark.parametrize("parent", [attention_config, _mixer_config])
@pytest.mark.parametrize(
    "grouping, inputs, outputs, stacked",
    [(AttentionGroupingConfig, 4, 1, False), (MeanStdGroupingConfig, 8, 4, True)],
)
def test_grouping_rejects_zero_weight_parametric_losses_before_initialization(
    parent, grouping, inputs, outputs, stacked
):
    child = _parametric_memory_child(inputs, outputs, stacked=stacked)
    memory = AttentionSourceMemoryConfig(
        grouping_config=grouping(chunk_size=2, model_config=child)
    )
    config = replace(parent(), source_memory_config=memory)
    before = torch.random.get_rng_state()
    with pytest.raises(
        ValueError,
        match=r"^source_memory_config\.grouping_config\.model_config.*auxiliary loss",
    ):
        config.build()
    assert torch.equal(before, torch.random.get_rng_state())


@pytest.mark.parametrize("parent", [attention_config, _mixer_config])
@pytest.mark.parametrize(
    "error", ["ParametricLayerHandlerConfig", "ParametricLayerConfig"]
)
def test_memory_rejects_mismatched_parametric_handlers_before_allocation(parent, error):
    child = _parametric_memory_child(4, 4)
    if error == "ParametricLayerHandlerConfig":
        child = replace(
            make_projection_model_config().layer_config,
            layer_model_config=child.layer_model_config,
        )
    else:
        child.layer_model_config = LinearLayerConfig(bias_flag=False)
    memory = AttentionSourceMemoryConfig(
        grouping_config=SumGroupingConfig(chunk_size=2), model_config=child
    )
    config = replace(parent(), source_memory_config=memory)
    before = torch.random.get_rng_state()
    with pytest.raises((TypeError, ValueError), match=error):
        config.build()
    assert torch.equal(before, torch.random.get_rng_state())


@pytest.mark.parametrize("parent", [attention_config, _mixer_config])
@pytest.mark.parametrize("penalty", [0.0, 0.25])
def test_parametric_memory_generator_can_return_its_own_sampler_loss(parent, penalty):
    memory = AttentionSourceMemoryConfig(
        grouping_config=SumGroupingConfig(chunk_size=2),
        model_config=_parametric_memory_child(4, 4, penalty=penalty),
    )
    model = replace(parent(), source_memory_config=memory).build().eval()
    tokens = torch.randn(2, 3, 4, requires_grad=True)
    output, _, loss = model(tokens, tokens, tokens)
    assert output.isfinite().all() and loss is not None
    if penalty:
        assert loss > 0
        (gradient,) = torch.autograd.grad(loss, tokens)
        assert gradient.isfinite().all() and gradient.any()
    else:
        assert loss.item() == 0


@pytest.mark.parametrize("stacked", [False, True])
def test_memory_generator_passes_layer_state_at_the_generator_boundary(stacked):
    template = make_projection_model_config()
    generator = template if stacked else template.layer_config
    config = AttentionSourceMemoryConfig(
        embedding_dim=4,
        grouping_config=SumGroupingConfig(chunk_size=2),
        model_config=generator,
    )
    # A plain Layer passes a tensor to its model. Another Layer or LayerStack
    # needs the state supplied by the generator itself.
    wrapped = replace(template.layer_config, layer_model_config=generator)
    before = torch.random.get_rng_state()
    with pytest.raises((TypeError, ValueError), match="layer_model_config"):
        replace(config, model_config=wrapped).build()
    assert torch.equal(before, torch.random.get_rng_state())

    memory = config.build().eval()
    source = torch.randn(5, 2, 4, requires_grad=True)
    rows, valid, loss = memory(source)
    assert rows.shape == (6, 4) and valid.all() and loss is None
    assert torch.autograd.grad(rows.square().sum(), source)[0].isfinite().all()


def test_memory_default_layout_translates_holes_to_sequence_major_valid_rows():
    config = AttentionSourceMemoryConfig(
        embedding_dim=4, grouping_config=SumGroupingConfig(chunk_size=2)
    )
    _mixer_config().registry_owner().VALIDATOR.validate_memory_config(config)
    memory = config.build().double()
    with torch.no_grad():
        memory.model.weight_params.copy_(torch.eye(4))
        memory.model.bias_params.fill_(3)
    missing = torch.tensor(
        [[False, True, True, True, False], [True, False, False, False, True]]
    )
    source = torch.arange(40, dtype=torch.float64).reshape(2, 5, 4)
    source[missing] = torch.nan
    source.requires_grad_()
    calls = []

    def observe(module, args, kwargs):
        calls.append((args[0], kwargs["skip_mask"]))

    with memory.register_forward_pre_hook(observe, with_kwargs=True):
        output, loss = memory.generate_source_memory(
            source, excluded_token_mask=missing
        )
    assert loss is None
    (call,) = calls
    clean = torch.where(missing[..., None], 0, source)
    torch.testing.assert_close(call[0], clean.transpose(0, 1))
    torch.testing.assert_close(call[1], (~missing.T).reshape(10, 1))
    expected = source.new_zeros(2, 3, 4)
    expected[0, 0] = source[0, 0] + 3
    expected[0, 2] = source[0, 4] + 3
    expected[1, 0] = source[1, 1] + 3
    expected[1, 1] = source[1, 2] + source[1, 3] + 3
    torch.testing.assert_close(output, expected)
    grad = torch.autograd.grad(output.sum(), source)[0]
    torch.testing.assert_close(grad, (~missing)[..., None].expand_as(grad).double())


@pytest.mark.parametrize("with_mixing_loss", [False, True])
def test_mixer_preserves_memory_loss_and_adds_mixing_loss_once(with_mixing_loss):
    from tests.unit.test_attention_model_mixer import _mixture_mixing_config

    class RegularizedLinear(LinearLayer):
        def get_auxiliary_loss(self):
            return self.weight_params.square().mean()

    class RegularizedLinearConfig(LinearLayerConfig):
        def _registry_owner(self):
            return RegularizedLinear

    config = _mixer_config()
    if with_mixing_loss:
        config.mixing_model_config = _mixture_mixing_config(auxiliary_loss_weight=0.25)
    config.source_memory_config = AttentionSourceMemoryConfig(
        grouping_config=SumGroupingConfig(chunk_size=2)
    )
    control = config.build().eval()
    config.source_memory_config.model_config = RegularizedLinearConfig(bias_flag=True)
    model = config.build().eval()
    model.load_state_dict(control.state_dict(), strict=True)
    tokens = torch.randn(2, 3, 4)
    baseline = control(tokens, tokens, tokens)
    if with_mixing_loss:
        assert baseline[2] is not None and baseline[2] > 0
    else:
        assert baseline[2] is None
    output, _, loss = model(tokens, tokens, tokens)
    weight = model.source_memory.model.weight_params
    memory_loss = weight.square().mean()
    torch.testing.assert_close(output, baseline[0])
    expected_loss = memory_loss + baseline[2] if with_mixing_loss else memory_loss
    torch.testing.assert_close(loss, expected_loss)
    (grad,) = torch.autograd.grad(loss, weight)
    if with_mixing_loss:
        (mix_grad,) = torch.autograd.grad(
            baseline[2], control.source_memory.model.weight_params
        )
        grad = grad - mix_grad
    torch.testing.assert_close(grad, 2 * weight / weight.numel())


def test_memory_rejects_invalid_group_type_and_row_scope():
    from emperor.augmentations.adaptive_parameters import (
        AdaptiveParameterGroupingScopeOptions,
    )

    config = AttentionSourceMemoryConfig(embedding_dim=4)
    with pytest.raises(
        TypeError, match=r"^Attention memory requires a concrete grouping_config\.$"
    ):
        config.build()
    config.grouping_config = SumGroupingConfig(
        chunk_size=2, scope=AdaptiveParameterGroupingScopeOptions.ROWS
    )
    with pytest.raises(
        ValueError, match=r"^Attention memory grouping must use SEQUENCE scope\.$"
    ):
        config.build()
    with pytest.raises(ValueError, match=r"^grouping feature_dim must be a positive"):
        attention_config(embedding_dim=0).build()


def test_memory_rejects_projection_with_wrong_chunk_count():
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
    with pytest.raises(
        ValueError,
        match=r"^Attention source memory projection must match the chunk count, "
        r"batch size, key/value expert count and feature width\.$",
    ):
        memory.append_to_projections(projections, source, source_length=3)
    rows, _, _ = memory(source)
    extended = memory.append_to_projections(projections, rows[:, None], source_length=3)
    assert extended.runtime_layout.source_extension_count == 2
    assert extended.runtime_layout.source_sequence_length == extended.key.size(0) == 5


def test_mixer_rejects_invalid_memory_config_and_inconsistent_mask_device():
    with pytest.raises(TypeError, match="source_memory_config"):
        replace(_mixer_config(), source_memory_config=object()).build()
    model = _mixer_config().build()
    inputs = torch.ones(2, 3, 4)
    mask = torch.zeros(2, 3, dtype=torch.bool, device="meta")
    with pytest.raises(ValueError, match="device"):
        model(inputs, inputs, inputs, mask)
    wrong_shape = torch.zeros(3, 2, dtype=torch.bool)
    with pytest.raises(ValueError, match="key padding mask must match"):
        model.validate_attention_masks(inputs, inputs, wrong_shape, None)
    with pytest.raises(ValueError, match="key padding mask must match"):
        model(inputs, inputs, inputs, wrong_shape)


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


@pytest.mark.parametrize("expert_mask", ["tokens", "memory"])
def test_memory_repeats_heads_for_each_expert_in_sample_order(expert_mask):
    config = AttentionSourceMemoryConfig(
        grouping_config=SumGroupingConfig(chunk_size=2)
    )
    masks = GroupedMemoryMask(config, num_heads=2)
    source = torch.ones(1, 2, 4)
    # Singleton sequences distinguish the query axis from the branch axis.
    by_head = torch.tensor([0.0, -torch.inf, 2.0, 3.0]).reshape(4, 1, 1)
    by_expert = torch.arange(8.0).reshape(8, 1, 1)
    tokens, memory = (
        (by_expert, by_head) if expert_mask == "tokens" else (by_head, by_expert)
    )
    inputs = MultiHeadAttentionInputs(
        query=source,
        key=source,
        value=source,
        attention_mask=tokens,
        runtime_layout=AttentionRuntimeLayout(2, 1, 1),
    )
    extended = masks.extend_masks(inputs, memory)
    repeated = by_head[[0, 1, 0, 1, 2, 3, 2, 3]]
    expected = torch.cat((by_expert, repeated), dim=-1)
    if expert_mask == "memory":
        expected = expected.flip(-1)
        expected[[1, 3], 0, 1] = -torch.inf
    torch.testing.assert_close(extended.attention_mask, expected)


@pytest.mark.parametrize("batch_size", [1, 2])
def test_memory_only_bias_preserves_token_visibility_and_branch_layout(batch_size):
    config = AttentionSourceMemoryConfig(
        grouping_config=SumGroupingConfig(chunk_size=2)
    )
    masks = GroupedMemoryMask(config, num_heads=1)
    source = torch.ones(3, batch_size, 4, dtype=torch.double)
    inputs = MultiHeadAttentionInputs(
        query=source,
        key=source,
        value=source,
        runtime_layout=AttentionRuntimeLayout(batch_size, 3, 3),
    )
    memory = source.new_tensor([[0, -torch.inf], [-1, 0], [1, 0]])
    result = masks.extend_masks(inputs, memory if batch_size == 1 else memory[None])
    expected = torch.cat((source.new_zeros(3, 3), memory), dim=1)
    torch.testing.assert_close(
        result.attention_mask, expected.expand(batch_size, -1, -1)
    )


def test_memory_validity_and_chunk_indices_follow_the_input_device():
    from torch.utils._python_dispatch import TorchDispatchMode

    class CheckIndices(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            if func is torch.ops.aten.index_select.default:
                # CPU tensors indexed by meta indices can return uninitialized data.
                assert args[2].device == args[0].device
            return func(*args, **(kwargs or {}))

    config = AttentionSourceMemoryConfig(
        grouping_config=SumGroupingConfig(chunk_size=2)
    )
    model = attention_config(num_heads=1, source_memory_config=config).build().eval()
    assert model.masks.grouped_memory_mask.cfg is model.cfg.source_memory_config
    tokens = torch.ones(1, 5, 4)
    token_mask = torch.zeros(5, 5, dtype=torch.bool)
    token_mask[:, 2] = True
    with torch.device("meta"), CheckIndices():
        _, valid, _ = model.projector.source_memory(tokens.transpose(0, 1))
        _, weights, _ = model(tokens, tokens, tokens, attention_mask=token_mask)
    assert valid.device == weights.device == tokens.device
    assert valid.all() and weights.shape == (1, 1, 5, 8)
    assert weights[..., [5, 7]].gt(0).all()
    assert not weights[..., 6].any()


def test_memory_checks_conditional_generator_even_when_all_rows_are_skipped():
    """A single local rank is sufficient to activate distributed row checks."""
    from datetime import timedelta

    from torch import distributed

    from emperor._validation import DistributedForward

    if not distributed.is_available() or not distributed.is_gloo_available():
        pytest.skip("This PyTorch build does not provide Gloo.")
    if distributed.is_initialized():
        pytest.skip("The caller already owns a distributed process group.")

    class CompleteBatchValidator(LinearLayer.VALIDATOR):
        @staticmethod
        def validate_conditional_forward(module):
            if module.training:
                raise ValueError("Generator requires every row in distributed mode.")

    class CompleteBatchLinear(LinearLayer):
        VALIDATOR = CompleteBatchValidator

    class CompleteBatchConfig(LinearLayerConfig):
        def _registry_owner(self):
            return CompleteBatchLinear

    memory = AttentionSourceMemoryConfig(
        embedding_dim=4,
        grouping_config=SumGroupingConfig(chunk_size=2),
        model_config=CompleteBatchConfig(bias_flag=False),
    ).build()
    DistributedForward.register(memory.model)
    source = torch.ones(3, 1, 4)
    no_valid_rows = torch.zeros(3, 1, dtype=torch.bool)
    try:
        distributed.init_process_group(
            backend="gloo",
            store=distributed.HashStore(),
            rank=0,
            world_size=1,
            timeout=timedelta(seconds=10),
        )
    except RuntimeError as error:
        if "Operation not permitted" in str(error) or "Cannot resolve 127.0.0.1" in str(
            error
        ):
            pytest.skip(f"Local Gloo sockets are unavailable. {error}")
        raise
    try:
        with pytest.raises(ValueError, match="requires every row"):
            memory(source, skip_mask=no_valid_rows)
        rows, valid, loss = memory.eval()(source, skip_mask=no_valid_rows)
        assert not valid.any() and not rows.any() and loss is None
    finally:
        distributed.destroy_process_group()
