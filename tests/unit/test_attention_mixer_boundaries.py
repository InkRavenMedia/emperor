"""Shared validation for padding-only projected methods and self-only token mixers."""

from dataclasses import replace

import pytest
import torch

from emperor import attention
from tests.support.attention import build_attention_config
from tests.unit.test_attention_model_mixer import (
    _mixer_config,
    _mixture_mixing_config,
    _recurrent_stack,
    _set_linear_parameters,
)


def selected(kind):
    if kind == "projected":
        return build_attention_config(
            attention.LinearAttentionConfig,
            num_heads=2,
            embedding_dim=4,
            batch_size=2,
            target_sequence_length=5,
            source_sequence_length=5,
            batch_first_flag=True,
            causal_attention_mask_flag=True,
        )
    return attention.FourierMixerConfig(
        embedding_dim=4, sequence_length=5, batch_first_flag=True
    )


@pytest.mark.parametrize("kind", ["token", "projected"])
def test_padding_and_identity_checked_before_execution(kind):
    cfg = selected(kind)
    layer = cfg.build()
    x = torch.randn(2, 5, 4)
    for mask in [
        torch.ones(2, 5) * -0.1,
        torch.full((2, 5), float("nan")),
        torch.ones(2, 5, dtype=torch.long),
        torch.ones(3, 5, dtype=torch.bool),
    ]:
        with pytest.raises((ValueError, TypeError, RuntimeError)):
            layer.validate_attention_masks(x, x, mask, None)
        with pytest.raises((ValueError, TypeError, RuntimeError)):
            layer(x, x, x, k_padding_mask=mask)
    with pytest.raises((ValueError, RuntimeError), match="attention.mask|pair"):
        layer.validate_attention_masks(x, x, None, torch.ones(5, 5, dtype=torch.bool))
    with pytest.raises((ValueError, RuntimeError), match="static"):
        layer(x, x, x, static_k=x)
    with pytest.raises((ValueError, RuntimeError), match="same|shared|self"):
        layer(x, x.clone(), x)


@pytest.mark.parametrize("batch_first", [False, True])
def test_token_mixer_restores_unbatched_layout_and_masks_padding(batch_first):
    cfg = replace(selected("token"), batch_first_flag=batch_first)
    layer = cfg.build()
    x = torch.randn(5, 4, requires_grad=True)
    excluded = torch.tensor([False, False, True, False, True])
    out, weights, loss = layer(x, x, x, k_padding_mask=excluded)
    assert weights is None and loss is None
    batched = x.unsqueeze(0 if batch_first else 1)
    padded = batched.masked_fill(
        (excluded[None, :] if batch_first else excluded[:, None]).unsqueeze(-1),
        float("nan"),
    )
    result = layer(
        padded,
        padded,
        padded,
        k_padding_mask=torch.zeros(1, 5).masked_fill(excluded, -torch.inf),
    )[0]
    torch.testing.assert_close(result.squeeze(0 if batch_first else 1), out)
    assert not out[excluded].any()
    assert not torch.autograd.grad(out.square().sum(), x)[0][excluded].any()


@pytest.mark.parametrize(
    "field,bad,exception,reason",
    [
        ("embedding_dim", True, TypeError, "must be int"),
        ("embedding_dim", 0, ValueError, "must be greater than 0"),
        ("sequence_length", -1, ValueError, "must be greater than 0"),
        ("batch_first_flag", 1, TypeError, "must be bool"),
        ("causal_attention_mask_flag", "false", TypeError, "must be a bool"),
        ("target_dtype", torch.int32, TypeError, "must be a floating torch dtype"),
        ("target_dtype", "float32", TypeError, "must be a floating torch dtype"),
    ],
)
def test_token_mixer_bad_settings_rejected_early(field, bad, exception, reason):
    cfg = replace(selected("token"), **{field: bad})
    before = torch.random.get_rng_state()
    with pytest.raises(exception, match=f"^{field} {reason}"):
        cfg.build()
    assert torch.equal(before, torch.random.get_rng_state())


@pytest.mark.parametrize(
    "settings",
    [
        {"dropout_probability": 0.2},
        {"zero_attention_flag": True},
        {"add_key_value_bias_flag": True},
    ],
)
def test_summary_settings_no_dense_fallback(settings):
    cfg = replace(selected("projected"), **settings)
    before = torch.random.get_rng_state()
    with pytest.raises(ValueError):
        cfg.build()
    assert torch.equal(before, torch.random.get_rng_state())


@pytest.mark.parametrize("kind", ["token", "projected"])
def test_monitor_reports_actual_outputs_without_fictitious_scores_after_failure_or_reentry(
    kind,
):
    from tests.support.monitor import CaptureLightningModule, TrainerStub

    model = selected(kind).build()
    container = CaptureLightningModule(layer=model)
    monitor = attention.AttentionMonitorCallback(log_every_n_steps=1)
    trainer = TrainerStub()
    baseline_keys = tuple(model.state_dict())
    x = torch.randn(2, 5, 4, requires_grad=True)
    reference = model(x, x, x)[0]
    monitor.on_fit_start(trainer, container)
    try:
        assert monitor._tracker_manager.module_names == ("layer",)
        with pytest.raises((ValueError, RuntimeError)):
            model(x, x, x, attention_mask=torch.ones(5, 5, dtype=torch.bool))
        nested = []

        def reenter(_module, _args):
            hook.remove()
            y = x.detach().clone()
            nested.append(model(y, y, y)[0])

        with model.register_forward_pre_hook(reenter) as hook:
            result = model(x, x, x)[0]
        torch.testing.assert_close(result, reference)
        torch.testing.assert_close(nested[0], reference)
        assert not any(
            ("probability" in tag and "dropout" not in tag)
            or "entropy" in tag
            or "approximate" in tag
            for tag in container.logged_tags
        )
        assert container.logged_tags.count("layer/attention/output_norm") == 2
        assert all(
            not value.requires_grad
            for _, value in container.logged
            if isinstance(value, torch.Tensor)
        )
    finally:
        monitor.on_fit_end(trainer, container)
    assert monitor._tracker_manager.module_names == ()
    assert "forward" not in vars(model)
    assert tuple(model.state_dict()) == baseline_keys
    assert torch.isfinite(torch.autograd.grad(result.sum(), x)[0]).all()


@pytest.mark.parametrize("prefix,pooled", [(0, False), (1, False), (1, True)])
def test_autocast_restores_query_dtype_across_special_token_policies(prefix, pooled):
    model = attention.DepthwiseMixerConfig(
        embedding_dim=3,
        sequence_length=7,
        batch_first_flag=True,
        special_tokens=prefix,
        special_token_pool_flag=pooled,
    ).build()
    x = torch.randn(2, 7, 3, requires_grad=True)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        out = model(x, x, x)[0]
    assert out.dtype == x.dtype
    assert torch.autograd.grad(out.sum(), x)[0].isfinite().all()


@pytest.mark.parametrize(
    "kind", [attention.IndependentAttentionConfig, attention.LinearAttentionConfig]
)
def test_projected_mixer_preserves_input_dtype_with_cpu_autocast(kind):
    layer = build_attention_config(
        kind,
        batch_size=2,
        embedding_dim=4,
        num_heads=2,
        target_sequence_length=5,
        source_sequence_length=5,
        batch_first_flag=True,
    ).build()
    x = torch.randn(2, 5, 4, requires_grad=True)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        out = layer(x, x, x)[0]
    assert out.dtype == x.dtype
    assert torch.autograd.grad(out.sum(), x)[0].isfinite().all()


@pytest.mark.parametrize(
    "kind", [attention.LinearAttentionConfig, attention.DifferentialAttentionConfig]
)
def test_summary_and_signed_paths_allow_meta_shape_inspection(kind):
    layer = (
        build_attention_config(
            kind,
            batch_size=2,
            num_heads=2,
            embedding_dim=4,
            target_sequence_length=5,
            source_sequence_length=5,
            batch_first_flag=True,
        )
        .build()
        .to("meta")
    )
    x = torch.empty(2, 5, 4, device="meta")
    output, weights, loss = layer(x, x, x)
    assert (
        output.shape == x.shape and output.is_meta and weights is None and loss is None
    )


@pytest.mark.parametrize(
    "data, exception, reason",
    [
        (None, TypeError, "must be a floating tensor"),
        (torch.zeros(5, 4, dtype=torch.int64), TypeError, "must be a floating tensor"),
        (
            torch.empty(2, 0, 4),
            ValueError,
            "must be a nonempty rank two or three tensor",
        ),
        (
            torch.empty(2, 5, 1, 4),
            ValueError,
            "must be a nonempty rank two or three tensor",
        ),
        (torch.empty(5, 7), ValueError, "requires embedding_dim=4"),
    ],
)
def test_token_preflight_and_execution_reject_the_same_bad_layout(
    data, exception, reason
):
    mixer = selected("token").build()
    message = rf"^Token mixer input {reason}\.$"
    with pytest.raises(exception, match=message):
        mixer.validate_attention_masks(data, data, None, None)
    with pytest.raises(exception, match=message):
        mixer(data, data, data)


def test_token_overrides_require_the_same_variant_before_any_allocation():
    with pytest.raises(TypeError, match="FourierMixerConfig"):
        selected("token").build(attention.DepthwiseMixerConfig(kernel_size=3))


def test_unimplemented_projection_and_token_operations_have_no_identity_fallback():
    from emperor.attention._config import ProjectionTemplates
    from emperor.attention._token_mixer import TokenMixer

    with pytest.raises(NotImplementedError):
        ProjectionTemplates().projection_shapes()
    operation = TokenMixer(
        attention.TokenMixerConfig(
            embedding_dim=4, sequence_length=3, batch_first_flag=True
        )
    )
    x = torch.randn(1, 3, 4)
    with pytest.raises(NotImplementedError):
        operation(x, x, x)


def test_mlp_mixer_exposes_mask_preflight_with_the_same_identity_rule():
    model = _mixer_config().build()
    x = torch.randn(2, 3, 4)
    padding = torch.tensor([[False, True, False], [False] * 3])
    model.validate_attention_masks(x, x, padding, None)
    with pytest.raises(RuntimeError, match="same tensor object"):
        model.validate_attention_masks(x, x.clone(), padding, None)
    with pytest.raises(RuntimeError, match="attention masks"):
        model.validate_attention_masks(x, x, padding, torch.eye(3, dtype=torch.bool))


def test_mlp_mixer_uses_the_nested_template_and_explicit_layout_overrides():
    from emperor.config import ModelConfig

    template = _mixer_config()
    parent = ModelConfig(sequence_length=19)
    parent.mixer_attention_config = template
    overrides = attention.MixerAttentionConfig(
        sequence_length=5, batch_first_flag=False
    )
    model = template.registry_owner()(parent, overrides)
    assert model.cfg == replace(template, sequence_length=5, batch_first_flag=False)
    assert template.sequence_length == 3 and template.batch_first_flag is True
    assert model.processor.mixing_model.input_dim == 5

    # This layout allows a batch larger than the token capacity.
    x = torch.randn(4, 6, 4)
    assert model(x, x, x)[0].shape == x.shape
    too_long = x.transpose(0, 1)
    with pytest.raises(RuntimeError, match="at most 5, got 6"):
        model.validate_attention_masks(too_long, too_long, None, None)
    with pytest.raises(
        TypeError, match="^Mixer attention overrides require MixerAttentionConfig"
    ):
        template.registry_owner()(parent, attention.SelfAttentionConfig())


@pytest.mark.parametrize("batch_first", [True, False])
def test_mlp_mixer_groups_channels_in_batch_order_for_either_token_layout(batch_first):
    from emperor.augmentations.adaptive_parameters import (
        AdaptiveParameterInputOrderOptions,
    )
    from tests.unit.test_attention_adaptive_grouping import (
        grouped_projection_model_config,
    )

    template = grouped_projection_model_config(group_count=2)
    cfg = _mixer_config(batch_first_flag=batch_first, mixing_model_config=template)
    layer = template.layer_config.layer_model_config
    grouping = layer.adaptive_augmentation_config.grouping_config
    before = torch.random.get_rng_state()
    with pytest.raises(
        ValueError,
        match=r"^MixerAttentionConfig\.mixing_model_config\..*input_order must be BATCH_FIRST",
    ):
        cfg.build()
    assert torch.equal(before, torch.random.get_rng_state())

    grouping.input_order = AdaptiveParameterInputOrderOptions.BATCH_FIRST
    model = cfg.build()
    leaf = model.processor.mixing_model[0].model
    generator = leaf.adaptive_behaviour.bias_model.model[0].model
    with torch.no_grad():
        leaf.weight_params.zero_()
        leaf.bias_params.zero_()
        generator.weight_params.copy_(torch.eye(3))
        generator.bias_params.zero_()
    x = torch.arange(24, dtype=torch.float32).reshape(2, 3, 4)
    expected = x.reshape(2, 3, 2, 2).sum(-1).repeat_interleave(2, dim=-1)
    if not batch_first:
        x, expected = x.transpose(0, 1), expected.transpose(0, 1)
    torch.testing.assert_close(model(x, x, x)[0], expected)


def test_mlp_mixer_preflight_checks_mixing_depth_memory_type_and_soft_routing():
    from tests.unit.test_expert_soft_moe import model_config as soft_model

    cfg = _mixer_config()
    invalid = replace(cfg.mixing_model_config, num_layers=0)
    with pytest.raises(ValueError, match="num_layers"):
        cfg.registry_owner().VALIDATOR.validate_config(
            replace(cfg, mixing_model_config=invalid)
        )
    with pytest.raises(
        TypeError,
        match="^source_memory_config must be a DynamicMemoryConfig or AttentionSourceMemoryConfig",
    ):
        replace(cfg, source_memory_config=invalid).build()
    nested = replace(_recurrent_stack(3), block_config=soft_model())
    with pytest.raises(
        ValueError,
        match="^Soft MoE token mixing requires a direct MixtureOfExpertsModelConfig",
    ):
        replace(cfg, mixing_model_config=nested).build()


@pytest.mark.parametrize("problem", ["bare_stack", "external_routes", "unreduced"])
def test_mlp_mixer_requires_owned_expert_routes_and_one_output_per_channel(problem):
    from emperor.experts import RoutingInitializationMode

    template = _mixture_mixing_config(configured_dim=3)
    leaf = template.stack_config.layer_config.layer_model_config
    if problem == "bare_stack":
        template = template.stack_config
    elif problem == "external_routes":
        leaf.routing_initialization_mode = RoutingInitializationMode.DISABLED
    else:
        leaf.compute_expert_mixture_flag = False
    reason = (
        "requires a MixtureOfExpertsModelConfig"
        if problem == "bare_stack"
        else "requires internal routing and a reduced mixture"
    )
    before = torch.random.get_rng_state()
    with pytest.raises(ValueError, match=f"mixing_model_config {reason}"):
        _mixer_config(mixing_model_config=template).build()
    assert torch.equal(before, torch.random.get_rng_state())


@pytest.mark.parametrize("problem", ["scorer_loss", "mutual_information"])
def test_mlp_mixer_rejects_unavailable_expert_loss_inputs(problem):
    from tests.unit.test_halting import stick_config

    template = _mixture_mixing_config(configured_dim=3)
    sampler = template.stack_config.layer_config.layer_model_config.sampler_config
    if problem == "scorer_loss":
        scorer = sampler.router_config.model_config
        scorer.num_layers = 2
        scorer.shared_halting_config = stick_config(ponder_cost_weight=0.1)
        reason = (
            "Routing scorers cannot carry auxiliary losses at .*mixing_model_config"
        )
    else:
        sampler.mutual_information_loss_weight = 0.1
        reason = "mixing_model_config.*mutual_information_loss_weight"
    before = torch.random.get_rng_state()
    with pytest.raises(ValueError, match=reason):
        _mixer_config(mixing_model_config=template).build()
    assert torch.equal(before, torch.random.get_rng_state())


@pytest.mark.parametrize("problem", ["capacity", "sinkhorn"])
@pytest.mark.parametrize("recurrent", [True, False])
def test_mlp_mixer_rejects_routing_across_flattened_examples(problem, recurrent):
    from emperor.sampler import SinkhornSelectionConfig

    template = _mixture_mixing_config(configured_dim=3)
    leaf = template.stack_config.layer_config.layer_model_config
    if problem == "capacity":
        leaf.capacity_factor = 0.1
    else:
        leaf.sampler_config.selection_config = SinkhornSelectionConfig(probability=1.0)
    if recurrent:
        template = replace(_recurrent_stack(3), block_config=template)
    before = torch.random.get_rng_state()
    with pytest.raises(
        ValueError, match="mixing_model_config.*independent token routing"
    ):
        _mixer_config(mixing_model_config=template).build()
    assert torch.equal(before, torch.random.get_rng_state())


def test_mlp_mixer_preflight_binds_the_memory_extended_width_before_allocation():
    from emperor.augmentations.adaptive_parameters import MeanGroupingConfig
    from models._projection_model import (
        default_adaptive_projection,
        projection_stack_config,
    )

    adaptive = default_adaptive_projection(hidden_dim=3, num_layers=1, bias_flag=False)
    stack = projection_stack_config(adaptive, num_layers=2, hidden_dim=3)
    cfg = _mixer_config(mixing_model_config=stack)
    memory = attention.AttentionSourceMemoryConfig(
        grouping_config=MeanGroupingConfig(chunk_size=2)
    )
    extended = replace(cfg, source_memory_config=memory)
    # Two memory slots change the first layer from 3 -> 3 to 5 -> 3.
    before = torch.random.get_rng_state()
    with pytest.raises(
        ValueError, match="share_generator_flag.*input_dim=5, output_dim=3"
    ):
        extended.build()
    assert torch.equal(before, torch.random.get_rng_state())

    plain = cfg.build()
    adaptive.adaptive_augmentation_config.weight_config.share_generator_flag = False
    for model in (plain, extended.build()):
        x = torch.randn(2, 3, 4, requires_grad=True)
        out = model(x, x, x)[0]
        assert out.shape == x.shape
        assert torch.autograd.grad(out.square().sum(), x)[0].isfinite().all()


@pytest.mark.parametrize("batch_first", [True, False])
def test_mlp_mixer_memory_averages_only_visible_tokens_and_skips_empty_chunks(
    batch_first,
):
    from emperor.augmentations.adaptive_parameters import MeanGroupingConfig

    cfg = replace(
        _mixer_config(embedding_dim=3, sequence_length=7, batch_first_flag=batch_first),
        source_memory_config=attention.AttentionSourceMemoryConfig(
            grouping_config=MeanGroupingConfig(chunk_size=2)
        ),
    )
    model = cfg.build().double()
    # Seven token slots and four memory slots. A nonzero generator bias
    # distinguishes an empty chunk from a chunk whose average is zero.
    weights = torch.arange(121, dtype=torch.double).reshape(11, 11) / 19
    _set_linear_parameters(model, weights, torch.zeros(11, dtype=torch.double))
    with torch.no_grad():
        model.source_memory.model.weight_params.copy_(torch.eye(3))
        model.source_memory.model.bias_params.fill_(3)
    padding = torch.tensor(
        [[False, True, True, True, False], [False, False, True, False, True]]
    )
    x = torch.arange(30, dtype=torch.double).reshape(2, 5, 3)
    x = x.masked_fill(padding[..., None], torch.nan).requires_grad_()
    tokens = x if batch_first else x.transpose(0, 1)
    actual, probabilities, loss = model(tokens, tokens, tokens, k_padding_mask=padding)
    assert probabilities is None and loss is None
    if not batch_first:
        actual = actual.transpose(0, 1)

    zero = x.new_zeros(3)
    memory = torch.stack(
        (
            torch.stack((x[0, 0] + 3, zero, x[0, 4] + 3, zero)),
            torch.stack((x[1, :2].mean(0) + 3, x[1, 3] + 3, zero, zero)),
        )
    )
    visible = x.masked_fill(padding[..., None], 0)
    extended = torch.cat((visible, x.new_zeros(2, 2, 3), memory), dim=1)
    expected = (extended.transpose(1, 2) @ weights[:, :5]).transpose(1, 2)
    expected = expected.masked_fill(padding[..., None], 0)
    torch.testing.assert_close(actual, expected)
    objective = torch.linspace(-1, 2, x.numel(), dtype=x.dtype).reshape_as(x)
    torch.testing.assert_close(
        torch.autograd.grad(actual, x, objective)[0],
        torch.autograd.grad(expected, x, objective)[0],
    )


def test_summary_owners_reject_relative_logits_before_allocating_projections():
    from emperor.embedding.relative import DynamicPositionalBiasConfig

    cfg = replace(
        selected("projected"),
        relative_positional_embedding_config=DynamicPositionalBiasConfig(
            embedding_dim=4, num_heads=2, max_positions=5
        ),
    )
    before = torch.random.get_rng_state()
    with pytest.raises(ValueError, match="relative positional"):
        cfg.build()
    assert torch.equal(before, torch.random.get_rng_state())


def test_meta_preflight_can_check_the_shapes_of_two_unknown_additive_biases():
    cfg = build_attention_config(
        attention.SelfAttentionConfig,
        embedding_dim=4,
        num_heads=2,
        batch_size=2,
        target_sequence_length=3,
        source_sequence_length=3,
        batch_first_flag=True,
    )
    model = cfg.build().to("meta")
    x = torch.empty(2, 3, 4, device="meta")
    model.validate_attention_masks(x, x, x.new_empty(2, 3), x.new_empty(3, 3))
    with pytest.raises((ValueError, RuntimeError), match="shape|size|dimension"):
        model.validate_attention_masks(x, x, x.new_empty(2, 3), x.new_empty(3, 4))


@pytest.mark.parametrize("heads,width", [(None, 4), (0, 4), (2, None)])
def test_unbound_head_geometry_fails_before_integer_division(heads, width):
    cfg = attention.SelfAttentionConfig(embedding_dim=width, num_heads=heads)
    with pytest.raises(ValueError, match="Head geometry"):
        cfg.registry_owner().VALIDATOR.validate_head_divisibility(cfg)


def test_larger_effective_batch_in_a_parent_expands_only_the_runtime_limit():
    model = selected("projected").build()
    x = torch.randn(4, 3, 4)
    with pytest.raises(ValueError, match="batch_size"):
        model(x, x, x)
    with pytest.raises(ValueError, match="multiplier"):
        model.expand_attention_batch_capacity(0)
    model.expand_attention_batch_capacity(2)
    assert model.batch_size == 4 and model.cfg.batch_size == 2
    output = model(x, x, x)[0]
    torch.testing.assert_close(
        output, torch.cat([model(t, t, t)[0] for t in x.chunk(2)])
    )


@pytest.mark.parametrize("kind", ["capacity", "sinkhorn"])
@pytest.mark.parametrize("batch_first", [False, True])
@pytest.mark.parametrize("recurrent", [False, True])
def test_mixer_routes_coupled_experts_with_independent_sample_losses(
    kind, batch_first, recurrent
):
    from emperor.sampler import SinkhornSelectionConfig

    torch.manual_seed(840)
    experts = _mixture_mixing_config(
        configured_dim=3, auxiliary_loss_weight=0.25 if kind == "capacity" else 0.0
    )
    leaf = experts.stack_config.layer_config.layer_model_config
    if kind == "capacity":
        leaf.capacity_factor = 0.1
    else:
        leaf.sampler_config.selection_config = SinkhornSelectionConfig(probability=1.0)
    model = replace(_recurrent_stack(3), block_config=experts) if recurrent else experts
    template = _mixer_config(batch_first_flag=batch_first, mixing_model_config=model)
    layer = (
        template.build(attention.MixerAttentionConfig(per_sample_routing_flag=True))
        .double()
        .eval()
    )
    assert template.per_sample_routing_flag is None
    with pytest.raises(ValueError, match="independent token routing"):
        layer.cfg.build(attention.MixerAttentionConfig(per_sample_routing_flag=False))

    samples = torch.arange(24, dtype=torch.double).reshape(2, 3, 4)
    padding = torch.tensor([[False, True, False], [False] * 3])
    hidden = samples if batch_first else samples.transpose(0, 1)
    hidden = hidden.requires_grad_()
    axis = 0 if batch_first else 1
    observed = []

    def record(module, inputs, output):
        observed.append(inputs[0].hidden.size(0))

    with layer.processor.mixing_model.register_forward_hook(record):
        actual, weights, loss = layer(hidden, hidden, hidden, k_padding_mask=padding)
    assert observed == [4, 4] and weights is None
    if kind == "capacity":
        assert loss.item() > 0
    else:
        assert loss.item() == 0
    separate = [
        layer(x, x, x, k_padding_mask=mask)
        for x, mask in zip(hidden.split(1, axis), padding.split(1), strict=True)
    ]
    reference = torch.cat([y for y, _, _ in separate], dim=axis)
    expected_loss = torch.stack([aux for _, _, aux in separate]).mean()
    torch.testing.assert_close(actual, reference)
    torch.testing.assert_close(loss, expected_loss)
    probe = torch.linspace(-1, 0.7, actual.numel(), dtype=actual.dtype).reshape_as(
        actual
    )
    inputs = (hidden, *layer.parameters())
    direct = torch.autograd.grad(
        (actual * probe).sum() + loss, inputs, allow_unused=True
    )
    expected = torch.autograd.grad(
        (reference * probe).sum() + expected_loss, inputs, allow_unused=True
    )
    torch.testing.assert_close(direct, expected)

    altered = hidden.detach().clone()
    altered.select(axis, 0).mul_(-2)
    result = layer(altered, altered, altered, k_padding_mask=padding)[0]
    torch.testing.assert_close(result.select(axis, 1), actual.select(axis, 1))
    assert not torch.equal(result.select(axis, 0), actual.select(axis, 0))


def test_mixer_rejects_mistyped_and_unused_per_sample_routing_before_build():
    before = torch.random.get_rng_state()
    with pytest.raises(TypeError, match="per_sample_routing_flag"):
        replace(_mixer_config(), per_sample_routing_flag=1).build()
    with pytest.raises(ValueError, match="per_sample_routing_flag"):
        replace(_mixer_config(), per_sample_routing_flag=True).build()
    assert torch.equal(before, torch.random.get_rng_state())
