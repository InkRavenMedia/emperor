"""Projector ownership, dimensions, failure order and information isolation."""

from copy import deepcopy
from dataclasses import fields, replace

import pytest
import torch

from emperor.attention import (
    IndependentAttentionConfig,
    MultiHeadAttentionConfig,
    SelfAttentionConfig,
    SelfAttentionProjectionStrategy,
    SparseTopKAttentionConfig,
)
from emperor.layers import ActivationOptions, LayerNormPositionOptions
from emperor.parametric import ParametricLayerHandlerConfig
from emperor.sampler import SinkhornSelectionConfig
from models._projection_model import (
    default_adaptive_projection,
    projection_stack_config,
)
from tests.support.attention import (
    build_attention_config,
    make_projection_model_config,
    make_recurrent_projection_model_config,
)
from tests.unit.test_attention_adaptive_grouping import grouped_projection_model_config
from tests.unit.test_attention_soft_moe import attention_config as soft_config
from tests.unit.test_grouped_attention_memory import memory_config
from tests.unit.test_parametric_behavioral_contracts import (
    _linear_stack,
    _parametric_config,
)

ROLES = ("query", "key", "value", "output")


def adaptive_stack(depth):
    return projection_stack_config(
        default_adaptive_projection(hidden_dim=6, num_layers=1),
        num_layers=depth,
        hidden_dim=7,
    )


def plain_config(family=IndependentAttentionConfig, **options):
    return build_attention_config(
        family,
        num_heads=2,
        embedding_dim=4,
        batch_size=2,
        batch_first_flag=True,
        target_sequence_length=6,
        source_sequence_length=6,
        self_attention_projection_strategy=SelfAttentionProjectionStrategy.SEPARATE,
        **options,
    )


def test_separate_projections_allow_distinct_templates_and_geometry():
    torch.manual_seed(11)
    cfg = plain_config(query_key_projection_dim=6, value_projection_dim=8)
    templates = MultiHeadAttentionConfig(
        query_model_config=adaptive_stack(1),
        key_model_config=make_projection_model_config(2, 9),
        value_model_config=adaptive_stack(2),
        output_model_config=make_projection_model_config(),
    )
    before = deepcopy(templates)
    cfg.projection_model_config = None
    model = cfg.build(templates)
    another = cfg.build(templates)
    for name, width, inputs, depth in (
        ("query", 6, 4, 1),
        ("key", 6, 4, 2),
        ("value", 8, 4, 2),
        ("output", 4, 8, 1),
    ):
        child = getattr(model.projector, name + "_model")
        assert child.cfg.output_dim == width and child.cfg.input_dim == inputs
        assert len(child.layers) == depth
        assert child is not getattr(another.projector, name + "_model")
        assert getattr(templates, name + "_model_config") == getattr(
            before, name + "_model_config"
        )
    assert cfg.query_model_config is None
    q, k, v = [torch.randn(2, n, 4, requires_grad=True) for n in (3, 5, 5)]
    out, weights, loss = model(q, k, v)
    assert out.shape == q.shape and weights is None
    (out.square().mean() + (0.0 if loss is None else loss)).backward()
    for x in (q, k, v):
        assert x.grad is not None and torch.isfinite(x.grad).all()
    for name in ROLES:
        parameters = list(getattr(model.projector, name + "_model").parameters())
        assert all(
            p.grad is not None and torch.isfinite(p.grad).all() for p in parameters
        )
        if name in ("query", "value"):
            assert len(parameters) > 2 * len(
                getattr(model.projector, name + "_model").layers
            )
    assert all(
        f.kw_only for f in fields(cfg) if f.name in {r + "_model_config" for r in ROLES}
    )


@pytest.mark.parametrize("role", ROLES)
@pytest.mark.parametrize("family", [SelfAttentionConfig, IndependentAttentionConfig])
def test_role_validation_precedes_parameter_initialization(role, family):
    cfg = plain_config(family, causal_attention_mask_flag=True)
    name = role + "_model_config"
    for template, error, reason in (
        (object(), TypeError, name),
        (make_projection_model_config(-1), ValueError, "num_layers"),
        (grouped_projection_model_config(), ValueError, name),
    ):
        before = torch.random.get_rng_state()
        with pytest.raises(error, match=reason):
            replace(cfg, **{name: template}).build()
        assert torch.equal(before, torch.random.get_rng_state())


@pytest.mark.parametrize("role", ROLES)
def test_role_grouping_is_validated_at_runtime(role):
    cfg = plain_config(SelfAttentionConfig)
    setattr(cfg, role + "_model_config", grouped_projection_model_config())
    layer = cfg.build()
    x = torch.randn(2, 4, 4)
    assert layer(x, x, x)[0].shape == x.shape
    with pytest.raises(ValueError, match="grouping"):
        layer(x, x, x, k_padding_mask=torch.ones(2, 4, dtype=torch.bool))
    longer = torch.randn(2, 6, 4)
    with pytest.raises(ValueError, match=role + "_model_config"):
        layer(longer, longer, longer)


def test_fusion_and_expert_owned_roles_reject_unused_templates():
    template = make_projection_model_config()
    fused = build_attention_config(SelfAttentionConfig)
    bad_kv = build_attention_config(
        SparseTopKAttentionConfig, use_kv_expert_models_flag=True
    )
    for cfg, role in (
        (fused, "query"),
        (bad_kv, "key"),
        (soft_config(), "output"),
        (plain_config(SparseTopKAttentionConfig), "query"),
    ):
        name = role + "_model_config"
        with pytest.raises(ValueError, match=name):
            replace(cfg, **{name: template}).build()
    kv = replace(
        fused, projection_strategy=SelfAttentionProjectionStrategy.FUSED_KEY_VALUE
    )
    with pytest.raises(ValueError, match="value_model_config"):
        replace(kv, value_model_config=template).build()
    layer = replace(
        kv,
        query_model_config=make_recurrent_projection_model_config(),
        output_model_config=adaptive_stack(2),
    ).build()
    x = torch.randn(4, 2, 12)
    assert layer(x, x, x)[0].shape == x.shape


@pytest.mark.parametrize("soft", [False, True])
def test_mixture_resolves_each_shared_key_and_value(soft):
    cfg = soft_config() if soft else plain_config(SparseTopKAttentionConfig)
    cfg.key_model_config = make_projection_model_config(num_layers=2)
    cfg.value_model_config = make_projection_model_config(num_layers=3)
    cfg.projection_model_config = None
    layer = cfg.build()
    assert len(layer.projector.key_model.layers) == 2
    assert len(layer.projector.value_model.layers) == 3
    x = torch.randn(2, 4, cfg.embedding_dim)
    assert layer(x, x, x)[0].shape == x.shape


def coupled_stack():
    nested = _parametric_config(input_dim=4, output_dim=4, top_k=2, num_experts=3)
    nested.sampler_config.selection_config = SinkhornSelectionConfig(probability=1.0)
    nested.sampler_config.normalize_probabilities_flag = True
    stack = _linear_stack(4, 4)
    stack.layer_config = ParametricLayerHandlerConfig(
        activation=ActivationOptions.DISABLED,
        layer_norm_position=LayerNormPositionOptions.DISABLED,
        dropout_probability=0.0,
        layer_model_config=nested,
    )
    return stack


@pytest.mark.parametrize("role", (*ROLES, "projection", "memory"))
def test_coupled_descendants_cannot_leak_across_masked_rows(role):
    cfg = plain_config(SelfAttentionConfig)
    if role == "memory":
        cfg.source_memory_flag = True
        cfg.source_memory_config = memory_config()
        cfg.source_memory_config.model_config = coupled_stack()
        name = "source_memory_config"
    else:
        name = role + "_model_config"
        setattr(cfg, name, coupled_stack())
    before = torch.random.get_rng_state()
    with pytest.raises(ValueError, match=name):
        replace(cfg, causal_attention_mask_flag=True).build()
    assert torch.equal(before, torch.random.get_rng_state())
    # Even without a mask coupling lets a different batch example change an output.
    with pytest.raises(ValueError, match=name):
        cfg.build()
    assert torch.equal(before, torch.random.get_rng_state())


@pytest.mark.parametrize("role", ROLES)
def test_projection_preflight_checks_masks_before_calling_any_child(role):
    cfg = plain_config(SelfAttentionConfig)
    setattr(cfg, role + "_model_config", grouped_projection_model_config())
    layer = cfg.build()
    x = torch.randn(2, 4, 4)
    mask = torch.zeros(2, 4, dtype=torch.bool)
    mask[:, -1] = True
    with pytest.raises(ValueError, match="grouping"):
        layer.validate_attention_masks(x, x, mask, None)
    with pytest.raises(ValueError, match="grouping"):
        layer.validate_attention_masks(x, x.clone(), None, None)


def test_plain_and_adaptive_layers_can_be_supplied_directly_with_independent_parameters():
    from emperor.linears import LinearLayerConfig

    torch.manual_seed(10)
    cfg = plain_config(query_key_projection_dim=6, value_projection_dim=8)
    template = LinearLayerConfig(input_dim=9, output_dim=9, bias_flag=False)
    layer = (
        replace(cfg, **{r + "_model_config": template for r in ROLES}).build().double()
    )
    models = [getattr(layer.projector, r + "_model") for r in ROLES]
    assert len({m.weight_params.data_ptr() for m in models}) == 4
    assert all(m.bias_params is None for m in models)
    assert template.input_dim == template.output_dim == 9
    q, k, v = [
        torch.randn(2, n, 4, dtype=torch.float64, requires_grad=True) for n in (3, 5, 5)
    ]
    out, _, aux = layer(q, k, v)
    assert aux is None
    wq, wk, wv, wo = (m.weight_params for m in models)
    oracle_q = (q @ wq).view(2, 3, 2, 3)
    oracle_k = (k @ wk).view(2, 5, 2, 3)
    oracle_v = (v @ wv).view(2, 5, 2, 4)
    weights = torch.softmax(
        torch.einsum("bthc,bshc->bhts", oracle_q, oracle_k) / (3**0.5), dim=-1
    )
    oracle = torch.einsum("bhts,bshc->bthc", weights, oracle_v).reshape(2, 3, 8) @ wo
    cotangent = torch.randn_like(oracle)
    inputs = (q, k, v, wq, wk, wv, wo)
    torch.testing.assert_close(out, oracle, atol=2e-12, rtol=2e-12)
    torch.testing.assert_close(
        torch.autograd.grad(out, inputs, cotangent),
        torch.autograd.grad(oracle, inputs, cotangent),
        atol=2e-11,
        rtol=2e-11,
    )
    layer = replace(
        cfg, query_model_config=default_adaptive_projection(hidden_dim=6, num_layers=1)
    ).build()
    assert hasattr(layer.projector.query_model, "adaptive_behaviour")
    layer(q.float(), k.float(), v.float())[0].sum().backward()
    assert all(p.grad is not None for p in layer.projector.query_model.parameters())


def test_independent_expert_templates_keep_actual_auxiliary_losses():
    from tests.support.attention import make_mixture_of_experts_model_config

    template = make_mixture_of_experts_model_config(
        4, 4, top_k=2, num_experts=3, expert_stack_num_layers=1, num_layers=1
    )
    leaf = template.stack_config.layer_config.layer_model_config
    leaf.weighted_parameters_flag = True
    leaf.sampler_config.switch_loss_weight = 0.2
    cfg = replace(
        plain_config(), query_model_config=template, value_model_config=template
    )
    layer = cfg.build()
    x = torch.randn(2, 4, 4, requires_grad=True)
    observed = []

    def record(module, args, result):
        observed.append(result.loss)

    with (
        layer.projector.query_model.register_forward_hook(record),
        layer.projector.value_model.register_forward_hook(record),
    ):
        _, _, loss = layer(x, x, x)
    assert len(observed) == 2
    assert all(value is not None and value.requires_grad for value in observed)
    expected = observed[0] + observed[1]
    torch.testing.assert_close(loss, expected)
    torch.testing.assert_close(
        torch.autograd.grad(loss, x, retain_graph=True),
        torch.autograd.grad(expected, x),
    )
    assert layer.projector.query_model is not layer.projector.value_model


def test_recurrent_bad_geometry_or_missing_transition_fails_before_initialization():
    recurrent = make_recurrent_projection_model_config()
    for template, width, message in (
        (recurrent, 6, "input_dim and output_dim"),
        (replace(recurrent, block_config=None), 4, "block_config"),
    ):
        cfg = plain_config(query_key_projection_dim=width, add_key_value_bias_flag=True)
        before = torch.random.get_rng_state()
        with pytest.raises(ValueError, match=message):
            replace(cfg, key_model_config=template).build()
        assert torch.equal(before, torch.random.get_rng_state())


@pytest.mark.parametrize(
    "changes",
    [
        {"max_steps": 0},
        {"max_steps": 1},
        {"iteration_increment": 0},
        {"initial_iterations": -1},
        {"recurrent_normalization": 1},
        {"block_config": object()},
    ],
)
def test_bad_recurrent_roles_fail_before_sibling_or_bias_initialization(changes):
    cfg = replace(
        plain_config(add_key_value_bias_flag=True),
        key_model_config=replace(make_recurrent_projection_model_config(), **changes),
    )
    before = torch.random.get_rng_state()
    with pytest.raises((TypeError, ValueError)):
        cfg.build()
    assert torch.equal(before, torch.random.get_rng_state())


@pytest.mark.parametrize("wrapped", [True, False])
@pytest.mark.parametrize("issue", ["bias-type", "bias-conflict", "missing-generator"])
def test_bad_leaf_fails_before_sibling_or_bias_initialization(wrapped, issue):
    stack = (
        make_projection_model_config() if issue == "bias-type" else adaptive_stack(2)
    )
    child = stack.layer_config.layer_model_config
    if issue == "bias-type":
        child.bias_flag = "no"
    elif issue == "bias-conflict":
        child.bias_flag = False
    else:
        child.adaptive_augmentation_config.bias_config.model_config = None
    cfg = replace(
        plain_config(add_key_value_bias_flag=True),
        key_model_config=stack if wrapped else child,
    )
    before = torch.random.get_rng_state()
    with pytest.raises((TypeError, ValueError)):
        cfg.build()
    assert torch.equal(before, torch.random.get_rng_state())


def test_inactive_shared_projection_is_not_used_for_template_discovery():
    from emperor.layers import LayerConfig
    from emperor.linears import LinearLayerConfig

    supplied = LinearLayerConfig(bias_flag=False)
    cfg = replace(
        plain_config(), **{role + "_model_config": supplied for role in ROLES}
    )
    assert LayerConfig.find_processing_linear_template(cfg) is supplied


@pytest.mark.parametrize("role", ["query", "output"])
@pytest.mark.parametrize(
    "issue", ["unreduced", "routeless", "stack-only", "global-capacity"]
)
def test_expert_override_requires_one_independently_routed_output_per_token(
    role, issue
):
    from emperor.experts import RoutingInitializationMode
    from tests.support.attention import make_mixture_of_experts_model_config

    template = make_mixture_of_experts_model_config(
        4, 4, top_k=2, num_experts=3, expert_stack_num_layers=1, num_layers=1
    )
    leaf = template.stack_config.layer_config.layer_model_config
    if issue == "unreduced":
        leaf.compute_expert_mixture_flag = False
    elif issue == "routeless":
        leaf.routing_initialization_mode = RoutingInitializationMode.DISABLED
        leaf.sampler_config = None
    elif issue == "global-capacity":
        leaf.capacity_factor = 0.5
    else:
        template = template.stack_config
    cfg = replace(plain_config(), **{role + "_model_config": template})
    before = torch.random.get_rng_state()
    with pytest.raises(ValueError, match=role + "_model_config"):
        cfg.build()
    assert torch.equal(before, torch.random.get_rng_state())


def _penalized_expert():
    from tests.support.attention import make_mixture_of_experts_model_config

    config = make_mixture_of_experts_model_config(
        4, 4, top_k=2, num_experts=3, expert_stack_num_layers=1, num_layers=1
    )
    leaf = config.stack_config.layer_config.layer_model_config
    leaf.weighted_parameters_flag = True
    leaf.sampler_config.switch_loss_weight = 0.2
    return config, leaf


@pytest.mark.parametrize(
    "family", [IndependentAttentionConfig, SparseTopKAttentionConfig]
)
@pytest.mark.parametrize("issue", ["mi", "scorer", "unreduced", "external"])
def test_wrapped_experts_reject_invalid_nested_state_and_missing_loss_paths(
    family, issue
):
    from emperor.experts import RoutingInitializationMode

    template, leaf = _penalized_expert()
    if issue == "mi":
        leaf.sampler_config.mutual_information_loss_weight = 0.15
    else:
        child, nested = _penalized_expert()
        leaf.sampler_config.router_config.model_config = child
        if issue == "external":
            nested.routing_initialization_mode = RoutingInitializationMode.DISABLED
            nested.sampler_config = None
        elif issue == "unreduced":
            nested.sampler_config.switch_loss_weight = 0
            nested.compute_expert_mixture_flag = False
    cfg = replace(plain_config(family), key_model_config=template)
    before = torch.random.get_rng_state()
    with pytest.raises(ValueError, match="key_model_config"):
        cfg.build()
    assert torch.equal(before, torch.random.get_rng_state())


@pytest.mark.parametrize(
    "family,cross",
    [
        (SelfAttentionConfig, False),
        (IndependentAttentionConfig, True),
        (IndependentAttentionConfig, False),
        (SparseTopKAttentionConfig, False),
        (SparseTopKAttentionConfig, True),
    ],
)
def test_penalized_roles_compact_only_eligible_source_and_query_rows(family, cross):
    torch.manual_seed(814)
    template, _ = _penalized_expert()
    roles = ("key", "value") if family is SparseTopKAttentionConfig else ROLES
    cfg = replace(
        plain_config(family), **{name + "_model_config": template for name in roles}
    )
    model = cfg.build().double().train()
    source = torch.randn(2, 6, 4, dtype=torch.float64, requires_grad=True)
    q = (
        torch.randn(2, 3, 4, dtype=torch.float64, requires_grad=True)
        if cross
        else source
    )
    padding = torch.tensor(
        [
            [False, True, False, True, False, False],
            [True, False, False, False, True, True],
        ]
    )
    counts = {}

    def record(module, args):
        counts[module] = args[0].hidden.size(0)

    handles = [
        getattr(model.projector, role + "_model").register_forward_pre_hook(record)
        for role in roles
    ]
    try:
        out, _, penalty = model(q, source, source, k_padding_mask=padding)
    finally:
        for handle in handles:
            handle.remove()
    for role in roles:
        samples = 6 if cross and role in ("query", "output") else 7
        assert counts[getattr(model.projector, role + "_model")] == samples
    changed = source.detach().masked_fill(padding[..., None], 5.25)
    comparison, _, revised = model(
        q if cross else changed,
        changed,
        changed,
        k_padding_mask=source.new_zeros(padding.shape).masked_fill(padding, -torch.inf),
    )
    valid = slice(None) if cross else ~padding
    torch.testing.assert_close(out[valid], comparison[valid], rtol=0, atol=0)
    torch.testing.assert_close(penalty, revised, rtol=0, atol=0)
    gradient = torch.autograd.grad(penalty, source)[0]
    assert not gradient[padding].any()
    assert gradient[~padding].any()


@pytest.mark.parametrize(
    "family",
    [SelfAttentionConfig, IndependentAttentionConfig, SparseTopKAttentionConfig],
)
def test_empty_penalized_projection_backward_with_plain_inputs(family):
    template, _ = _penalized_expert()
    cfg = replace(
        plain_config(family), key_model_config=template, value_model_config=template
    )
    model = cfg.build()
    x = torch.randn(2, 4, 4)
    output, _, loss = model(x, x, x, k_padding_mask=torch.ones(2, 4, dtype=torch.bool))
    assert output.isfinite().all() and loss.item() == 0
    loss.backward()
    assert any(p.grad is not None for p in model.parameters())
    assert all(p.grad is None or not p.grad.any() for p in model.parameters())


@pytest.mark.parametrize("fused", [False, True])
def test_fused_source_penalties_cannot_use_discarded_inputs_with_static_sources(fused):
    dim = 12 if fused else 8
    child = _parametric_config(input_dim=4, output_dim=dim, top_k=2, num_experts=3)
    child.sampler_config.switch_loss_weight = 0.2
    stack = _linear_stack(4, dim)
    stack.layer_config = ParametricLayerHandlerConfig(
        activation=ActivationOptions.DISABLED,
        layer_norm_position=LayerNormPositionOptions.DISABLED,
        dropout_probability=0.0,
        layer_model_config=child,
    )
    cfg = replace(
        plain_config(SelfAttentionConfig),
        projection_strategy=SelfAttentionProjectionStrategy.FUSED
        if fused
        else SelfAttentionProjectionStrategy.FUSED_KEY_VALUE,
        projection_model_config=stack,
        query_model_config=None if fused else make_projection_model_config(),
        output_model_config=make_projection_model_config(),
    )
    layer = cfg.build()
    q = torch.randn(2, 5, 4)
    source = q if fused else torch.randn_like(q)
    static = torch.randn(4, 5, 2)
    calls = []

    def record(module, args):
        calls.append(module)

    child_model = (
        layer.projector.qkv_model if fused else layer.projector.key_value_model
    )
    with child_model.register_forward_pre_hook(record):
        with pytest.raises(ValueError, match="static"):
            layer(q, source, source, static_k=static, static_v=static)
    assert not calls


def test_completely_padded_shared_kv_clears_nested_sampler_observations():
    from emperor.sampler import SamplerModel

    template, _ = _penalized_expert()
    cfg = replace(
        plain_config(SparseTopKAttentionConfig),
        key_model_config=template,
        value_model_config=template,
    )
    cfg.experts_config.sampler_config.switch_loss_weight = 0.25
    model = cfg.build()
    x = torch.randn(2, 6, 4)
    y, _, loss = model(x, x, x)
    samplers = [m for m in model.modules() if isinstance(m, SamplerModel)]
    assert len(samplers) >= 3 and all(m.get_auxiliary_loss() > 0 for m in samplers)
    partial = torch.arange(6)[None, :].expand(2, -1) >= 3
    a = model(x, x, x, partial)
    changed = x.masked_fill(partial[..., None], 12.5)
    b = model(changed, changed, changed, partial)
    torch.testing.assert_close(a, b, rtol=0, atol=0)
    out, _, empty = model(x, x, x, torch.ones_like(partial))
    assert not empty.item() and not out.any()
    assert all(not m.get_auxiliary_loss().item() for m in samplers)
    (loss + y.mean()).backward()


def test_recurrent_role_requires_wrapped_expert_transition():
    template, _ = _penalized_expert()
    recurrent = make_recurrent_projection_model_config()
    recurrent.block_config = template.stack_config
    cfg = replace(plain_config(), key_model_config=recurrent)
    before = torch.random.get_rng_state()
    with pytest.raises(ValueError, match="MixtureOfExpertsModelConfig"):
        cfg.build()
    assert torch.equal(before, torch.random.get_rng_state())
    recurrent.block_config = template
    layer = cfg.build()
    x = torch.randn(2, 5, 4, requires_grad=True)
    out, _, loss = layer(x, x, x)
    assert out.isfinite().all() and loss.requires_grad
    assert torch.autograd.grad(loss, x)[0].isfinite().all()


@pytest.mark.parametrize(
    "kind",
    [
        "expert_leaf",
        "expert_depth",
        "router_leaf",
        "parametric_topk",
        "adaptive_leaf",
        "adaptive_depth",
        "shared_adaptive_depth",
    ],
)
def test_descendant_preflight_checks_active_generator_expert_and_router_templates(kind):
    cfg = plain_config(SelfAttentionConfig, add_key_value_bias_flag=True)
    child, leaf = _penalized_expert()
    if kind == "expert_leaf":
        leaf.expert_model_config.layer_config.layer_model_config.bias_flag = 2
    elif kind == "expert_depth":
        leaf.expert_model_config.num_layers = -3
    elif kind == "router_leaf":
        leaf.sampler_config.router_config.model_config.layer_config.layer_model_config.bias_flag = 2
    elif kind == "parametric_topk":
        inner = _parametric_config(input_dim=4, output_dim=4, top_k=2, num_experts=3)
        inner.sampler_config.top_k = 0
        child = _linear_stack(4, 4)
        child.layer_config = ParametricLayerHandlerConfig(
            activation=ActivationOptions.DISABLED,
            layer_norm_position=LayerNormPositionOptions.DISABLED,
            dropout_probability=0.0,
            layer_model_config=inner,
        )
    else:
        child = default_adaptive_projection(hidden_dim=6, num_layers=1)
        augmentation = child.adaptive_augmentation_config
        generator = augmentation.bias_config.model_config
        if kind == "adaptive_leaf":
            generator.layer_config.layer_model_config.bias_flag = 2
        else:
            generator.num_layers = -3
            if kind == "shared_adaptive_depth":
                augmentation.model_config = generator
                augmentation.bias_config.model_config = None
    cfg.key_model_config = child
    state = torch.random.get_rng_state()
    with pytest.raises((ValueError, TypeError), match="bias_flag|num_layers|top_k"):
        cfg.build()
    assert torch.equal(state, torch.random.get_rng_state())


@pytest.mark.parametrize("role", ["expert", "router", "generator"])
@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("layer_model_config", None),
        ("bias_flag", None),
        ("last_layer_bias_option", "invalid"),
        ("activation", None),
        ("activation", "invalid"),
        ("dropout_probability", 1.3),
        ("layer_norm_position", None),
        ("layer_norm_position", "invalid"),
    ],
)
def test_projection_descendants_use_effective_output_overrides_before_rng(
    role, field, value
):
    cfg = plain_config(SelfAttentionConfig, add_key_value_bias_flag=True)
    child, leaf = _penalized_expert()
    if role == "expert":
        stack = leaf.expert_model_config
    elif role == "router":
        stack = leaf.sampler_config.router_config.model_config
    else:
        child = default_adaptive_projection(hidden_dim=6, num_layers=1)
        stack = child.adaptive_augmentation_config.bias_config.model_config
    if field == "last_layer_bias_option":
        stack.last_layer_bias_option = value
    elif field == "bias_flag":
        stack.layer_config.layer_model_config.bias_flag = value
    else:
        setattr(stack.layer_config, field, value)
    cfg.key_model_config = child
    if role != "router" and field in (
        "activation",
        "dropout_probability",
        "layer_norm_position",
    ):
        # A single final layer explicitly suppresses these postprocessing fields.
        before = deepcopy(child)
        layer = cfg.build()
        x = torch.randn(2, 5, 4)
        assert layer(x, x, x)[0].isfinite().all()
        assert child == before
        # The same fields affect the hidden layer of a deeper stack.
        stack.num_layers = 2
    state = torch.random.get_rng_state()
    with pytest.raises((TypeError, ValueError), match=field + "|last layer bias"):
        cfg.build()
    assert torch.equal(state, torch.random.get_rng_state())


@pytest.mark.parametrize("kind", ["linear", "adaptive", "expert"])
@pytest.mark.parametrize("strategy", list(SelfAttentionProjectionStrategy))
def test_shared_template_accepts_the_same_models_as_individual_roles(kind, strategy):
    from emperor.linears import LinearLayerConfig

    if kind == "expert":
        template, _ = _penalized_expert()
    elif kind == "adaptive":
        template = default_adaptive_projection(hidden_dim=6, num_layers=1)
    else:
        template = LinearLayerConfig(bias_flag=False)
    initial = deepcopy(template)
    config = replace(
        plain_config(SelfAttentionConfig),
        projection_strategy=strategy,
        projection_model_config=template,
    )
    torch.manual_seed(207)
    first = config.build()
    second = config.build()
    assert template == initial
    models = [
        getattr(first.projector, name + "_model") for name in config.projection_shapes()
    ]
    assert len(set(map(id, models))) == len(models)
    assert all(type(m) is template.registry_owner() for m in models)
    assert set(first.parameters()).isdisjoint(second.parameters())
    data = torch.randn(2, 4, 4, requires_grad=True)
    mask = torch.tensor([[False, True, False, False], [False] * 4])
    # Top-k routing may leave individual experts unused. Check every
    # parameter of every active child, including the routers.
    active = set()

    def record(module, args, result):
        active.update(module.parameters(recurse=False))

    handles = [
        module.register_forward_hook(record)
        for module in first.modules()
        if list(module.parameters(recurse=False))
    ]
    try:
        result, _, aux = first(data, data, data, k_padding_mask=mask)
    finally:
        for handle in handles:
            handle.remove()
    objective = (result * torch.randn_like(result)).sum()
    if kind == "expert":
        assert aux is not None and aux.requires_grad and aux > 0
        objective = objective + aux
        assert all(active.intersection(model.parameters()) for model in models)
    else:
        assert active == set(first.parameters())
    gradients = torch.autograd.grad(objective, [data, *active])
    assert all(grad.isfinite().all() for grad in gradients)
    assert gradients[0].count_nonzero()


def test_all_visible_padding_preserves_expert_rows_and_frozen_all_hidden_is_zero():
    template, _ = _penalized_expert()
    model = (
        replace(plain_config(), key_model_config=template, value_model_config=template)
        .build()
        .eval()
    )
    x = torch.randn(2, 4, 4, requires_grad=True)
    plain, _, loss = model(x, x, x)
    declared, _, aux = model(
        x, x, x, k_padding_mask=torch.zeros(2, 4, dtype=torch.bool)
    )
    torch.testing.assert_close(plain, declared, rtol=0, atol=0)
    torch.testing.assert_close(loss, aux, rtol=0, atol=0)
    assert loss.requires_grad and loss > 0
    model.requires_grad_(False)
    result, _, empty = model(x, x, x, k_padding_mask=torch.ones(2, 4, dtype=torch.bool))
    assert result.isfinite().all() and empty.item() == 0
    assert empty.requires_grad and not torch.autograd.grad(empty, x)[0].any()


def test_expert_override_without_an_expert_stack_rejected_at_configuration():
    template, _ = _penalized_expert()
    template.stack_config = None
    with pytest.raises(TypeError, match="expert projection.*LayerStackConfig"):
        replace(plain_config(), query_model_config=template).build()


@pytest.mark.parametrize("role", ROLES)
def test_token_mixers_are_not_independent_row_projectors(role):
    from emperor.attention import FourierMixerConfig

    stack = make_projection_model_config()
    stack.layer_config.layer_model_config = FourierMixerConfig(
        sequence_length=2,
        embedding_dim=4,
        batch_first_flag=True,
    )
    cfg = replace(plain_config(), **{role + "_model_config": stack})
    before = torch.random.get_rng_state()
    with pytest.raises(ValueError, match=role + "_model_config.*flattened"):
        cfg.build()
    assert torch.equal(before, torch.random.get_rng_state())


def test_shared_query_and_value_are_cleaned_when_the_key_is_independent():
    layer = plain_config().build().eval()
    x = torch.randn(2, 4, 4)
    key = torch.randn_like(x)
    padding = torch.tensor([[False, True, False, True], [True, False, False, False]])
    dirty = x.masked_fill(padding[..., None], float("nan")).requires_grad_()
    clean = x.masked_fill(padding[..., None], 0)
    result = layer(dirty, key, dirty, k_padding_mask=padding)[0]
    expected = layer(clean, key, clean, k_padding_mask=padding)[0]
    torch.testing.assert_close(result, expected)
    (grad,) = torch.autograd.grad(result.square().sum(), dirty)
    assert grad.isfinite().all() and not grad[padding].any() and grad[~padding].any()


@pytest.mark.parametrize(
    "family", [IndependentAttentionConfig, SparseTopKAttentionConfig]
)
@pytest.mark.parametrize("batch_first", [False, True])
def test_target_and_source_padding_compact_their_own_routing_rows(family, batch_first):
    torch.manual_seed(154)
    template, _ = _penalized_expert()
    sparse = family is SparseTopKAttentionConfig
    cfg = replace(
        plain_config(family),
        batch_first_flag=batch_first,
        projection_model_config=template,
    )
    if sparse:
        cfg.experts_config.sampler_config.switch_loss_weight = 0.1
    model = cfg.build().double().eval()
    query = torch.randn(2, 3, 4, dtype=torch.float64, requires_grad=True)
    source = torch.randn(2, 5, 4, dtype=torch.float64, requires_grad=True)
    qp = torch.tensor([[False, True, False], [True, True, False]])
    sp = torch.tensor(
        [[False, True, True, False, True], [True, False, True, True, True]]
    )

    def run(q, s, qmask, smask):
        if not batch_first:
            q, s = q.transpose(0, 1), s.transpose(0, 1)
        out, _, aux = model(q, s, s, k_padding_mask=smask, query_padding_mask=qmask)
        return (out if batch_first else out.transpose(0, 1)), aux

    output, loss = run(query, source, qp, sp)
    modified, penalty = run(
        query.detach().masked_fill(qp[..., None], float("nan")),
        source.detach().masked_fill(sp[..., None], float("nan")),
        torch.zeros_like(qp, dtype=query.dtype).masked_fill(qp, -torch.inf),
        sp,
    )
    torch.testing.assert_close(output[~qp], modified[~qp], rtol=0, atol=0)
    torch.testing.assert_close(penalty, loss, rtol=0, atol=0)
    assert loss > 0 and torch.isfinite(modified).all()
    grad_q, grad_s = torch.autograd.grad(
        output[~qp].square().sum() + loss, (query, source)
    )
    assert grad_q[qp].count_nonzero() == 0 and grad_s[sp].count_nonzero() == 0
    assert grad_q[~qp].count_nonzero() and grad_s[~sp].count_nonzero()

    all_padded, empty_loss = run(
        query, source, torch.ones_like(qp), torch.ones_like(sp)
    )
    assert torch.isfinite(all_padded).all() and empty_loss.item() == 0
    empty_loss.backward()


def test_explicit_target_padding_checks_layout_type_and_independent_query():
    model = plain_config().build()
    q = torch.randn(2, 3, 4)
    s = torch.randn(2, 5, 4)
    for mask in (
        "all",
        torch.ones(2, 3, dtype=torch.long),
        torch.ones(2, 5, dtype=torch.bool),
        torch.full((2, 3), float("nan")),
        torch.full((2, 3), float("inf")),
    ):
        with pytest.raises(
            (ValueError, TypeError), match="query_padding_mask|bias must be finite"
        ):
            model(q, s, s, query_padding_mask=mask)
    with pytest.raises(ValueError, match="query_padding_mask"):
        model(q, q, q, query_padding_mask=torch.ones(2, 3, dtype=torch.bool))


def test_unbatched_query_padding_is_distinct_from_the_source():
    template, _ = _penalized_expert()
    model = replace(plain_config(), projection_model_config=template).build().eval()
    q, s = torch.randn(3, 4), torch.randn(5, 4)
    excluded = torch.tensor([False, True, False])
    full, _, full_loss = model(q, s, s, query_padding_mask=excluded)
    compact, _, compact_loss = model(q[~excluded], s, s)
    torch.testing.assert_close(full[~excluded], compact)
    torch.testing.assert_close(full_loss, compact_loss)


def test_capped_sparse_cross_routing_rejects_inactive_target_rows():
    cfg = plain_config(SparseTopKAttentionConfig)
    cfg.experts_config.capacity_factor = 0.5
    model = cfg.build().eval()
    q, s = torch.randn(2, 3, 4), torch.randn(2, 5, 4)
    padding = torch.zeros(2, 3, dtype=torch.bool)
    output, _, _ = model(q, s, s, query_padding_mask=padding)
    assert torch.isfinite(output).all()
    padding[1, 2] = True
    with pytest.raises(ValueError, match="cross-attention queries"):
        model(q, s, s, query_padding_mask=padding)


@pytest.mark.parametrize(
    "kind",
    [
        "SelfAttentionConfig",
        "IndependentAttentionConfig",
        "DifferentialAttentionConfig",
        "LinearAttentionConfig",
        "LinformerAttentionConfig",
        "PerformerAttentionConfig",
    ],
)
def test_query_padding_keeps_projection_overflow_out_of_valid_gradients(kind):
    import emperor.attention as attention
    from emperor.linears import LinearLayerConfig

    cfg = replace(
        plain_config(getattr(attention, kind)),
        target_dtype=torch.float16,
        projection_model_config=LinearLayerConfig(bias_flag=False),
    )
    layer = cfg.build().eval()
    with torch.no_grad():
        for name, param in layer.projector.named_parameters():
            if param.ndim == 2:
                torch.nn.init.eye_(param)
                if name.startswith("query_model."):
                    param.mul_(2)
    q = torch.zeros(1, 2, 4, dtype=torch.float16)
    q[0, 0, 0] = 0.5
    source = torch.zeros(1, 3, 4, dtype=q.dtype)
    source[0, :, 0] = torch.tensor([1.0, -1.0, 2.0])
    padding = torch.tensor([[False, True]])

    def read(replacement):
        queries = q.clone()
        queries[0, 1, 0] = replacement
        queries.requires_grad_()
        keys = source.clone().requires_grad_()
        result = layer(queries, keys, keys, query_padding_mask=padding)[0]
        grads = torch.autograd.grad(
            result[0, 0].float().sum(), (queries, keys, *layer.parameters())
        )
        assert result.isfinite().all() and all(grad.isfinite().all() for grad in grads)
        return result[0, 0], grads

    clean = read(0.0)
    torch.testing.assert_close(read(torch.finfo(q.dtype).max), clean, atol=0, rtol=0)


@pytest.mark.parametrize("autocast", [False, True])
@pytest.mark.parametrize("shared", [False, True])
@pytest.mark.parametrize(
    "kind",
    [
        "SelfAttentionConfig",
        "LinearAttentionConfig",
        "DifferentialAttentionConfig",
        "PerformerAttentionConfig",
    ],
)
def test_padding_is_safe_before_hidden_projection_stages(kind, shared, autocast):
    import emperor.attention as attention
    from emperor.linears import LinearLayerConfig

    dtype = torch.float32 if autocast else torch.float16
    cfg = replace(
        plain_config(getattr(attention, kind)),
        query_model_config=make_projection_model_config(2, 4, False),
        projection_model_config=LinearLayerConfig(bias_flag=False),
        target_dtype=dtype,
    )
    torch.manual_seed(101)
    layer = cfg.build().eval()
    with torch.no_grad():
        for parameter in layer.projector.parameters():
            if parameter.ndim == 2:
                torch.nn.init.eye_(parameter)
        next(layer.projector.query_model.parameters()).mul_(2 if autocast else 1024)
    padding = torch.tensor([[False, True, False]])
    query = torch.tensor(
        [[[0.001, 0.002, 0.003, 0.004], [0.0] * 4, [-0.002] * 4]], dtype=dtype
    )

    def evaluate(replacement):
        q = query.clone()
        q[0, 1, 0] = replacement
        q.requires_grad_()
        source = (
            q if shared else torch.eye(4, dtype=dtype).unsqueeze(0).requires_grad_()
        )
        masks = {"k_padding_mask" if shared else "query_padding_mask": padding}
        with torch.autocast("cpu", dtype=torch.float16, enabled=autocast):
            out = layer(q, source, source, **masks)[0]
        loss = (out[~padding].float() * torch.arange(1.0, 5.0)).sum()
        inputs = (q,) if shared else (q, source)
        gradients = torch.autograd.grad(loss, (*inputs, *layer.parameters()))
        assert all(g.isfinite().all() for g in gradients)
        assert not gradients[0][padding].any()
        return out[~padding], gradients

    reference = evaluate(0.0)
    torch.testing.assert_close(
        evaluate(65504.0 if autocast else 100.0), reference, atol=0, rtol=0
    )


@pytest.mark.parametrize("shared", [False, True])
def test_query_halting_controller_uses_bound_width_and_preflights_before_params(shared):
    from tests.unit.test_halting import stick_config

    query = make_projection_model_config(2, 4, False)
    controller = stick_config(threshold=0)
    if shared:
        query.shared_halting_config = controller
    else:
        query.layer_config.halting_config = controller
    cfg = replace(plain_config(), query_model_config=query)
    before = torch.random.get_rng_state()
    with pytest.raises(ValueError, match="threshold"):
        cfg.build()
    assert torch.equal(before, torch.random.get_rng_state())
    controller.threshold = 0.9
    controller.input_dim = None
    layer = cfg.build()
    assert controller.input_dim is None
    x = torch.randn(2, 4, 4, requires_grad=True)
    _, _, loss = layer(x, x, x)
    assert loss is not None and loss.requires_grad
    assert torch.autograd.grad(loss, x)[0].isfinite().all()


@pytest.mark.parametrize("role", ["key", "value"])
@pytest.mark.parametrize("autocast", [False, True])
@pytest.mark.parametrize("case", ["shared", "alias", "alias_padded", "separate"])
def test_hidden_source_is_sanitized_even_when_a_query_uses_the_same_tensor(
    role, autocast, case
):
    from emperor import attention
    from emperor.linears import LinearLayerConfig

    kind = {
        "shared": SelfAttentionConfig,
        "alias": IndependentAttentionConfig,
        "alias_padded": attention.LinearAttentionConfig,
        "separate": IndependentAttentionConfig,
    }[case]
    dtype = torch.float32 if autocast else torch.float16
    cfg = replace(
        plain_config(kind),
        projection_model_config=LinearLayerConfig(bias_flag=False),
        target_dtype=dtype,
        **{role + "_model_config": make_projection_model_config(2, 4, False)},
    )
    layer = cfg.build().eval()
    with torch.no_grad():
        for param in layer.projector.parameters():
            torch.nn.init.eye_(param)
        layer.projector.query_model.weight_params[0, :].zero_()
        next(getattr(layer.projector, role + "_model").parameters()).mul_(
            2 if autocast else 1024
        )
    padding = torch.tensor([[False, True, False]])
    source = 0.001 * torch.tensor(
        [[[1, 2, 3, 4], [0, 2, 0, 1], [2, 1, 1, 3]]], dtype=dtype
    )
    masks = (
        dict(query_padding_mask=padding, k_padding_mask=padding)
        if case == "alias_padded"
        else dict(attention_mask=padding.expand(3, -1))
    )

    def evaluate(replacement):
        x = source.clone()
        x[0, 1, 0] = replacement
        x.requires_grad_()
        y = source.clone()
        if case == "shared":
            inputs = (x, x, x)
        elif case == "separate":
            inputs = (y, x, x)
        else:
            inputs = (x, x, y) if role == "key" else (x, y, x)
        with torch.autocast("cpu", dtype=torch.float16, enabled=autocast):
            out = layer(*inputs, **masks)[0]
        grads = torch.autograd.grad(
            out[~padding].float().sum(), (x, *layer.parameters())
        )
        assert out.isfinite().all() and all(grad.isfinite().all() for grad in grads)
        return out, grads

    clean = evaluate(0.0)
    torch.testing.assert_close(
        evaluate(65504.0 if autocast else 100.0), clean, rtol=0, atol=0
    )


@pytest.mark.parametrize(
    "kind",
    [
        "SelfAttentionConfig",
        "DifferentialAttentionConfig",
        "IndependentAttentionConfig",
    ],
)
@pytest.mark.parametrize("autocast", [True, False])
@pytest.mark.parametrize("case", ["cross", "heads", "self", "combined"])
def test_query_without_visible_keys_does_not_overflow_before_masking(
    kind, autocast, case
):
    from emperor import attention
    from emperor.linears import LinearLayerConfig

    dtype = torch.float32 if autocast else torch.float16
    layer = (
        replace(
            plain_config(getattr(attention, kind)),
            projection_model_config=LinearLayerConfig(bias_flag=False),
            query_model_config=make_projection_model_config(2, 4, False),
            target_dtype=dtype,
        )
        .build()
        .eval()
    )
    with torch.no_grad():
        for p in layer.projector.parameters():
            torch.nn.init.eye_(p)
        next(layer.projector.query_model.parameters()).mul_(2)
    mask = torch.zeros(3, 3, dtype=torch.bool)
    mask[-1] = True
    mask[:, -1] = True
    padding = None
    if case == "heads":
        mask = (
            torch.zeros_like(mask, dtype=dtype)
            .masked_fill(mask, -torch.inf)
            .expand(2, -1, -1)
        )
    if case == "combined":
        mask[-1, -1] = False
        padding = torch.tensor([[False, False, True]])
    base = torch.eye(4, dtype=dtype)[:3].unsqueeze(0)

    def evaluate(value):
        q = base.clone()
        q[0, 2, 0] = value
        q.requires_grad_()
        source = q if case == "self" else base
        with torch.autocast("cpu", dtype=torch.float16, enabled=autocast):
            out = layer(q, source, source, attention_mask=mask, k_padding_mask=padding)[
                0
            ]
        grads = torch.autograd.grad(out[:, :2].float().sum(), (q, *layer.parameters()))
        assert out.isfinite().all() and not out[:, -1].any()
        assert all(g.isfinite().all() for g in grads)
        return out, grads

    torch.testing.assert_close(evaluate(65504.0), evaluate(0.0), rtol=0, atol=0)


@pytest.mark.parametrize("site", ["layer", "inner"])
@pytest.mark.parametrize("defect", ["threshold", "last_layer_bias_option"])
def test_invalid_expert_controller_fails_before_sibling_allocation(site, defect):
    from emperor.layers import LastLayerBiasOptions
    from tests.support.attention import make_mixture_of_experts_model_config
    from tests.unit.test_halting import stick_config

    expert = make_mixture_of_experts_model_config(
        4, 4, num_layers=2, num_experts=3, top_k=2, expert_stack_num_layers=2
    )
    layer = expert.stack_config.layer_config
    leaf = layer.layer_model_config
    leaf.weighted_parameters_flag = True
    controller = stick_config()
    if site == "inner":
        layer = leaf.expert_model_config.layer_config
        leaf.expert_model_config.hidden_dim = 4
    layer.halting_config = controller
    if defect == "threshold":
        controller.threshold = 0.0
    else:
        controller.halting_gate_config.last_layer_bias_option = (
            LastLayerBiasOptions.DEFAULT
        )
    cfg = replace(
        plain_config(), query_model_config=expert, add_key_value_bias_flag=True
    )
    before = torch.random.get_rng_state()
    with pytest.raises(ValueError, match=defect):
        cfg.build()
    assert torch.equal(before, torch.random.get_rng_state())


@pytest.mark.parametrize("strategy", list(SelfAttentionProjectionStrategy))
def test_hiding_a_source_column_keeps_its_independent_finite_query_and_gradient(
    strategy,
):
    import math

    from emperor.linears import LinearLayerConfig

    cfg = replace(
        plain_config(SelfAttentionConfig),
        target_dtype=torch.float16,
        projection_strategy=strategy,
        projection_model_config=LinearLayerConfig(bias_flag=False),
    )
    layer = cfg.build().eval()
    projector = layer.projector
    eye = torch.eye(4, dtype=torch.float16)
    with torch.no_grad():
        projector.output_model.weight_params.copy_(eye)
        if strategy == SelfAttentionProjectionStrategy.FUSED:
            projector.qkv_model.weight_params.copy_(
                torch.cat((eye / 128, eye, eye), dim=1)
            )
        else:
            projector.query_model.weight_params.copy_(eye / 128)
            if strategy == SelfAttentionProjectionStrategy.FUSED_KEY_VALUE:
                projector.key_value_model.weight_params.copy_(
                    torch.cat((eye, eye), dim=1)
                )
            else:
                projector.key_model.weight_params.copy_(eye)
                projector.value_model.weight_params.copy_(eye)
    x = torch.zeros(1, 3, 4, dtype=torch.float16)
    x[0, :, 0] = torch.tensor([1.0, 256.0, -1.0])
    x.requires_grad_()
    pair = torch.tensor([[False, True, False]]).expand(3, -1)
    output = layer(x, x, x, attention_mask=pair)[0][0, 1, 0]
    expected = math.tanh(2 / math.sqrt(2))
    assert output.item() == pytest.approx(expected, abs=0.001)
    grad = torch.autograd.grad(output, x)[0][0, 1, 0]
    assert grad.item() == pytest.approx(
        (1 - expected**2) / 128 / math.sqrt(2), abs=3e-6
    )


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_explicit_target_eligibility_preserves_ordinary_unpenalized_reads(dtype):
    torch.manual_seed(942)
    layer = replace(plain_config(), target_dtype=dtype).build().eval()
    x = torch.randn(2, 3, 4, dtype=dtype, requires_grad=True)
    source = torch.randn(2, 4, 4, dtype=dtype, requires_grad=True)
    eligibility = torch.tensor([[False, True, False], [True, True, False]])

    def run(mask):
        result = layer(x, source, source, query_padding_mask=mask)[0]
        return result, torch.autograd.grad(
            result.square().sum(), (x, source, *layer.parameters())
        )

    torch.testing.assert_close(run(eligibility), run(None), atol=0, rtol=0)


@pytest.mark.parametrize("strategy", list(SelfAttentionProjectionStrategy))
def test_excluding_a_query_keeps_its_live_key_value_contribution(strategy):
    from emperor.linears import LinearLayerConfig

    cfg = replace(
        plain_config(SelfAttentionConfig),
        target_dtype=torch.float16,
        projection_strategy=strategy,
        projection_model_config=LinearLayerConfig(bias_flag=False),
    )
    module = cfg.build().eval()
    identity = torch.eye(4, dtype=torch.float16)
    with torch.no_grad():
        for param in module.projector.parameters():
            param.copy_(identity.repeat(1, param.size(1) // 4))
    x = identity[:3].clone().requires_grad_()
    # Queries 0 and 2 can only read the token whose own query row is blank.
    pair = torch.tensor([[True, False, True], [True] * 3, [True, False, True]])
    result = module(x, x, x, attention_mask=pair)[0]
    torch.testing.assert_close(result[[0, 2]], x[[1, 1]], atol=0, rtol=0)
    assert not result[1].any()
    grad = torch.autograd.grad(result.sum(), x)[0]
    torch.testing.assert_close(grad[1], x.new_full((4,), 2), atol=0, rtol=0)
    assert not grad[[0, 2]].any()


@pytest.mark.parametrize("shared", [False, True])
def test_projection_preflight_resolves_separate_stack_and_layer_widths(shared):
    from emperor.compression import CompressionAxisOptions, CompressionConfig
    from tests.unit.test_halting import stick_config

    query = make_projection_model_config(2, 4, False)
    query.compression_config = CompressionConfig(
        axis=CompressionAxisOptions.FEATURE, max_slots=3
    )
    query.layer_config.compression_config = CompressionConfig(
        axis=CompressionAxisOptions.FEATURE, max_slots=2
    )
    if shared:
        query.shared_halting_config = stick_config()
    else:
        query.layer_config.halting_config = stick_config()
    layer = replace(plain_config(), query_model_config=query).build().eval()
    for branch in layer.projector.query_model:
        assert branch.pipeline.halting.model.input_dim == 3
        assert branch.model.weight_params.shape == (2, 2)
    tokens = torch.randn(1, 3, 4, requires_grad=True)
    output, _, loss = layer(tokens, tokens, tokens)
    assert loss is not None
    assert torch.autograd.grad(output.square().sum() + loss, tokens)[0].isfinite().all()
