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
