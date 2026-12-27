"""Bound generator geometry, inactive defaults and projection loss ownership."""

from copy import deepcopy

import pytest
import torch

from emperor.attention import (
    IndependentAttentionConfig,
    SelfAttentionConfig,
    SelfAttentionProjectionStrategy,
)
from emperor.augmentations import adaptive_parameters as adaptive
from emperor.layers import ActivationOptions
from models._projection_model import (
    default_adaptive_projection,
    projection_stack_config,
)
from tests.unit.test_attention_projection_roles import plain_config
from tests.unit.test_grouped_attention_memory import memory_config
from tests.unit.test_halting import stick_config


def adaptive_generator_case(problem):
    from emperor.augmentations.adaptive_parameters import OuterProductMaskConfig

    uses_weight = problem in ("depth", "weight_share", "weight_gate")
    template = default_adaptive_projection(
        hidden_dim=4, num_layers=3, bias_flag=not uses_weight
    )
    augmentation = template.adaptive_augmentation_config
    generator = (
        augmentation.weight_config if uses_weight else augmentation.bias_config
    ).model_config
    if problem == "gate":
        augmentation.bias_config.gate_activation = "invalid"
    elif problem == "decay":
        augmentation.bias_config.decay_config = True
    elif problem == "depth":
        augmentation.weight_config.generator_depth = 0
    elif problem == "weight_gate":
        augmentation.weight_config.share_generator_flag = False
        generator.layer_config.halting_config = stick_config()
    elif problem == "mask":
        augmentation.mask_config = OuterProductMaskConfig(
            mask_threshold=0.5,
            mask_surrogate_scale=1.0,
            mask_floor=0.0,
            model_config=generator,
            share_generator_flag=True,
        )
    elif problem == "shared_loss":
        generator.shared_halting_config = stick_config(ponder_cost_weight=0.2)
        augmentation.model_config = generator
        augmentation.bias_config.model_config = None
    elif problem == "threshold":
        generator.layer_config.halting_config = stick_config(
            threshold=0, ponder_cost_weight=0.0
        )
    elif problem == "loss":
        generator.layer_config.halting_config = stick_config(ponder_cost_weight=0.2)
    return template


@pytest.mark.parametrize("role", ["key", "stack", "fused", "memory"])
@pytest.mark.parametrize(
    "problem,reason",
    [
        ("gate", "gate_activation"),
        ("decay", "decay_config"),
        ("depth", "generator_depth"),
        ("weight_gate", "halting_config"),
        ("threshold", "threshold"),
        ("loss", "bias_config.*auxiliary loss"),
        ("shared_loss", "bias_config.*auxiliary loss"),
    ],
)
def test_adaptive_generator_preflight_preserves_rng_and_losses(role, problem, reason):
    cfg = plain_config(SelfAttentionConfig, add_key_value_bias_flag=True)
    child = adaptive_generator_case(problem)
    if role == "memory":
        cfg.source_memory_flag = True
        cfg.source_memory_config = memory_config()
        cfg.source_memory_config.model_config = child
    elif role == "fused":
        cfg.projection_strategy = SelfAttentionProjectionStrategy.FUSED
        cfg.projection_model_config = child
    else:
        cfg.key_model_config = (
            projection_stack_config(child, num_layers=2, hidden_dim=4)
            if role == "stack"
            else child
        )
    original = deepcopy(cfg)
    before = torch.random.get_rng_state()
    with pytest.raises((TypeError, ValueError), match=reason):
        cfg.build()
    assert cfg == original
    assert torch.equal(before, torch.random.get_rng_state())


@pytest.mark.parametrize("slot", ["attention", "mean_std", "key"])
@pytest.mark.parametrize("problem", ["mask", "weight_share"])
def test_adaptive_generator_binds_real_rectangular_widths_before_allocation(
    slot, problem
):
    from emperor.augmentations.adaptive_parameters import (
        AttentionGroupingConfig,
        MeanStdGroupingConfig,
    )

    child = adaptive_generator_case(problem)
    if slot == "key":
        cfg = plain_config(
            IndependentAttentionConfig,
            add_key_value_bias_flag=True,
            query_key_projection_dim=6,
        )
        cfg.key_model_config = child
    else:
        cfg = plain_config(SelfAttentionConfig, add_key_value_bias_flag=True)
        cls = AttentionGroupingConfig if slot == "attention" else MeanStdGroupingConfig
        cfg.source_memory_flag = True
        cfg.source_memory_config = memory_config()
        cfg.source_memory_config.grouping_config = cls(chunk_size=2, model_config=child)
    state = torch.random.get_rng_state()
    with pytest.raises(ValueError, match="share_generator_flag"):
        cfg.build()
    assert torch.equal(state, torch.random.get_rng_state())

    settings = child.adaptive_augmentation_config
    active = settings.mask_config if problem == "mask" else settings.weight_config
    active.share_generator_flag = False
    model = cfg.build().eval()
    x = torch.randn(2, 5, 4, requires_grad=True)
    y, _, loss = model(x, x, x)
    assert loss is None and y.isfinite().all()
    assert torch.autograd.grad(y.square().sum(), x)[0].isfinite().all()


def test_adaptive_generator_ignores_unused_fallback_controller_and_keeps_outer_loss():
    template = default_adaptive_projection(hidden_dim=4, num_layers=2)
    augmentation = template.adaptive_augmentation_config
    fallback = deepcopy(augmentation.bias_config.model_config)
    fallback.shared_halting_config = stick_config()
    augmentation.model_config = fallback
    cfg = plain_config()
    cfg.key_model_config = projection_stack_config(template, num_layers=2, hidden_dim=4)
    cfg.key_model_config.shared_halting_config = stick_config(ponder_cost_weight=0.5)
    before = deepcopy(cfg)
    model = cfg.build().double().eval()
    x = torch.randn(2, 5, 4, dtype=torch.float64, requires_grad=True)
    observed = []

    def store_loss(module, args, state):
        observed.append(state.loss)

    with model.projector.key_model.register_forward_hook(store_loss):
        _, _, loss = model(x, x, x)
    assert cfg == before and loss is not None
    assert len(observed) == 1 and observed[0] is not None
    torch.testing.assert_close(loss, observed[0])
    assert loss.requires_grad and loss.item() > 0


@pytest.mark.parametrize(
    "problem", ["layer_config", "normalization_learnable_scale_flag"]
)
def test_adaptive_weight_generator_validates_bound_fields_before_rng(problem):
    from emperor.augmentations.adaptive_parameters import (
        WeightNormalizationConfig,
        WeightNormalizationOptions,
        WeightNormalizationPositionOptions,
    )

    cfg = plain_config(add_key_value_bias_flag=True)
    template = default_adaptive_projection(hidden_dim=4, num_layers=2, bias_flag=False)
    weight = template.adaptive_augmentation_config.weight_config
    cfg.key_model_config = template
    if problem == "layer_config":
        weight.model_config.layer_config = None
    else:
        weight.normalization_config = WeightNormalizationConfig(
            normalization_option=WeightNormalizationOptions.RMS,
            normalization_position_option=WeightNormalizationPositionOptions.AFTER_DEPTH_SUM,
            normalization_learnable_scale_flag=True,
        )
    before = torch.random.get_rng_state()
    with pytest.raises((ValueError, TypeError), match=problem):
        cfg.build()
    assert torch.equal(before, torch.random.get_rng_state())


def _dormant_bias_template():
    template = default_adaptive_projection(hidden_dim=4, num_layers=2)
    augmentation = template.adaptive_augmentation_config
    fallback = deepcopy(augmentation.bias_config.model_config)
    fallback.shared_halting_config = stick_config(ponder_cost_weight=0.25)
    augmentation.model_config = fallback
    return template


@pytest.mark.parametrize(
    "role", ["query", "key", "value", "output", "fused", "attention", "mean_std"]
)
def test_unused_generator_does_not_change_masks_static_sources_or_losses(role):
    cfg = plain_config(SelfAttentionConfig)
    template = _dormant_bias_template()
    if role in ("attention", "mean_std"):
        cls = (
            adaptive.AttentionGroupingConfig
            if role == "attention"
            else adaptive.MeanStdGroupingConfig
        )
        cfg.source_memory_flag = True
        cfg.source_memory_config = memory_config()
        cfg.source_memory_config.grouping_config = cls(
            chunk_size=2, model_config=template
        )
    elif role == "fused":
        cfg.projection_strategy = SelfAttentionProjectionStrategy.FUSED
        cfg.projection_model_config = template
    else:
        setattr(cfg, role + "_model_config", template)
    original = deepcopy(cfg)
    torch.manual_seed(81)
    model = cfg.build().double().eval()
    assert cfg == original
    template.adaptive_augmentation_config.model_config = None
    torch.manual_seed(81)
    control = cfg.build().double().eval()
    torch.testing.assert_close(model.state_dict(), control.state_dict(), atol=0, rtol=0)
    x = torch.randn(2, 5, 4, dtype=torch.float64, requires_grad=True)
    for pad in (None, torch.ones(2, 5, dtype=torch.bool)):
        actual = model(x, x, x, k_padding_mask=pad)
        reference = control(x, x, x, k_padding_mask=pad)
        assert reference[2] is None
        torch.testing.assert_close(actual, reference, atol=0, rtol=0)
    if role in ("key", "value"):
        static = torch.randn(4, 5, 2, dtype=x.dtype)
        kwargs = {"static_k": static} if role == "key" else {"static_v": static}
        torch.testing.assert_close(
            model(x, x, x, **kwargs), control(x, x, x, **kwargs), atol=0, rtol=0
        )


@pytest.mark.parametrize("stacked", [False, True])
def test_hidden_half_source_remains_isolated_with_an_unused_generator(stacked):
    torch.manual_seed(941)
    cfg = plain_config()
    template = _dormant_bias_template()
    cfg.key_model_config = (
        projection_stack_config(template, num_layers=2, hidden_dim=4)
        if stacked
        else template
    )
    model = cfg.build().half().eval()
    with torch.no_grad():
        for parameter in model.projector.key_model.parameters():
            if parameter.ndim == 2:
                parameter.fill_(1)
    q = torch.randn(2, 5, 4, dtype=torch.float16)
    s = torch.randn_like(q)
    s[:, 3] = torch.finfo(s.dtype).max
    s.requires_grad_()
    blocked = torch.zeros(5, 5, dtype=torch.bool)
    blocked[:, 3] = True
    y, _, loss = model(q, s, s, attention_mask=blocked)
    assert y.isfinite().all() and loss is None
    objective = (y.float() * torch.linspace(-1, 1, y.numel()).view_as(y)).sum()
    gradients = torch.autograd.grad(objective, (s, *model.parameters()))
    assert not gradients[0][:, 3].any()
    assert all(grad.isfinite().all() for grad in gradients)


@pytest.mark.parametrize("shared", [False, True])
@pytest.mark.parametrize("role", ["query", "fused", "memory"])
def test_hidden_generator_controller_checks_bound_hidden_width(role, shared):
    template = default_adaptive_projection(hidden_dim=6, num_layers=2)
    generator = template.adaptive_augmentation_config.bias_config.model_config
    controller = stick_config(ponder_cost_weight=0.0)
    if shared:
        generator.shared_halting_config = controller
    else:
        generator.layer_config.halting_config = controller
    cfg = plain_config(SelfAttentionConfig, add_key_value_bias_flag=True)
    if role == "memory":
        cfg.source_memory_flag = True
        cfg.source_memory_config = memory_config()
        cfg.source_memory_config.model_config = template
    elif role == "fused":
        cfg.projection_strategy = SelfAttentionProjectionStrategy.FUSED
        cfg.projection_model_config = template
    else:
        cfg.query_model_config = template
    before = torch.random.get_rng_state()
    with pytest.raises(ValueError, match="input_dim, hidden_dim, and output_dim"):
        cfg.build()
    assert torch.equal(before, torch.random.get_rng_state())


def _component_template(kind):
    template = default_adaptive_projection(hidden_dim=4, num_layers=2)
    aug = template.adaptive_augmentation_config
    generator = aug.bias_config.model_config
    if kind == "bias":
        return template, generator
    aug.bias_config = None
    if kind == "affine":
        aug.bias_config = adaptive.AffineTransformDynamicBiasConfig(
            model_config=generator
        )
    elif kind == "bank":
        aug.bias_config = adaptive.WeightedBankDynamicBiasConfig(
            model_config=generator,
            bank_expansion_factor=adaptive.BankExpansionFactorOptions.FACTOR_OF_FOUR,
        )
    elif kind == "diagonal":
        aug.diagonal_config = adaptive.StandardDynamicDiagonalConfig(
            model_config=generator, output_activation=ActivationOptions.DISABLED
        )
    else:
        variant, axis = {
            "outer": (adaptive.OuterProductMaskConfig, None),
            "sum": (adaptive.BroadcastSumMaskConfig, None),
            "diag_mask": (adaptive.DiagonalAxisMaskConfig, None),
            "rows": (
                adaptive.PerAxisScoreMaskConfig,
                adaptive.MaskDimensionOptions.ROW,
            ),
            "cols": (
                adaptive.TopSliceAxisMaskConfig,
                adaptive.MaskDimensionOptions.COLUMN,
            ),
            "source_rows": (
                adaptive.WeightInformedScoreAxisMaskConfig,
                adaptive.MaskDimensionOptions.ROW,
            ),
            "source_cols": (
                adaptive.WeightInformedScoreAxisMaskConfig,
                adaptive.MaskDimensionOptions.COLUMN,
            ),
        }[kind]
        aug.mask_config = variant(
            model_config=generator,
            mask_threshold=0.3,
            mask_floor=0.12,
            mask_surrogate_scale=0.9,
            **({"mask_dimension_option": axis} if axis is not None else {}),
        )
    return template, generator


@pytest.mark.parametrize("kind", ["bias", "affine", "diagonal", "outer", "diag_mask"])
@pytest.mark.parametrize("child", ["adaptive", "parametric"])
def test_hidden_only_generator_requires_an_ordinary_linear_leaf(kind, child):
    from tests.unit.test_attention_memory_contracts import _parametric_memory_child

    cfg = plain_config(add_key_value_bias_flag=True)
    cfg.key_model_config, generator = _component_template(kind)
    if child == "adaptive":
        generator.layer_config.layer_model_config = default_adaptive_projection(
            hidden_dim=4, num_layers=1
        )
    else:
        generator.layer_config = _parametric_memory_child(4, 4)
    before = torch.random.get_rng_state()
    with pytest.raises(TypeError, match="LinearLayer"):
        cfg.build()
    assert torch.equal(before, torch.random.get_rng_state())


@pytest.mark.parametrize(
    "kind,widths",
    [
        ("bias", (6,)),
        ("affine", (2,)),
        ("bank", (4,)),
        ("diagonal", (4,)),
        ("outer", (4, 6)),
        ("sum", (4, 6)),
        ("diag_mask", (1,)),
        ("rows", (4,)),
        ("cols", (6,)),
        ("source_rows", (6,)),
        ("source_cols", (4,)),
    ],
)
def test_bound_hidden_generator_uses_its_own_output_geometry(kind, widths):
    from emperor.layers import LayerStack

    cfg = plain_config(query_key_projection_dim=6, add_key_value_bias_flag=True)
    cfg.key_model_config, generator = _component_template(kind)
    before = deepcopy(cfg)
    baseline = cfg.build().eval()
    stacks = [
        m for m in baseline.projector.key_model.modules() if isinstance(m, LayerStack)
    ]
    assert tuple(m.cfg.output_dim for m in stacks) == widths
    assert cfg == before
    generator.shared_halting_config = stick_config(ponder_cost_weight=0.0)
    state = torch.random.get_rng_state()
    if any(width != 4 for width in widths):
        with pytest.raises(ValueError, match="input_dim, hidden_dim, and output_dim"):
            cfg.build()
        assert torch.equal(state, torch.random.get_rng_state())
    else:
        model = cfg.build().eval()
        x = torch.randn(2, 5, 4, requires_grad=True)
        y, _, loss = model(x, x, x)
        assert loss is None and y.isfinite().all()
        assert torch.autograd.grad(y.square().sum(), x)[0].isfinite().all()


@pytest.mark.parametrize("role", ["memory", "key", "mix"])
@pytest.mark.parametrize("kind", ["bias", "outer", "diagonal"])
@pytest.mark.parametrize("bad_threshold", [False, True])
def test_parametric_children_validate_inner_controller_separately_from_router(
    role, kind, bad_threshold
):
    from tests.unit.test_attention_memory_contracts import _parametric_memory_child
    from tests.unit.test_attention_model_mixer import _mixer_config

    template = _parametric_memory_child(4, 4, penalty=0.27, stacked=role != "memory")
    layer = template if role == "memory" else template.layer_config
    aug = layer.layer_model_config.adaptive_augmentation_config
    component, generator = _component_template(kind)
    field = {
        "bias": "bias_config",
        "outer": "mask_config",
        "diagonal": "diagonal_config",
    }[kind]
    setattr(aug, field, getattr(component.adaptive_augmentation_config, field))
    if bad_threshold:
        generator.layer_config.halting_config = stick_config(
            threshold=0, ponder_cost_weight=0.0
        )
        reason = "threshold"
    else:
        generator.shared_halting_config = stick_config(ponder_cost_weight=0.2)
        reason = field + ".*auxiliary loss"
    if role == "mix":
        cfg = _mixer_config(sequence_length=4, mixing_model_config=template)
    else:
        cfg = plain_config(SelfAttentionConfig, add_key_value_bias_flag=True)
        if role == "key":
            cfg.key_model_config = template
        else:
            cfg.source_memory_flag = True
            cfg.source_memory_config = memory_config()
            cfg.source_memory_config.model_config = template
    original = deepcopy(cfg)
    before = torch.random.get_rng_state()
    with pytest.raises(ValueError, match=reason):
        cfg.build()
    assert cfg == original
    assert torch.equal(before, torch.random.get_rng_state())


@pytest.mark.parametrize("role", ["memory", "key", "key_stack", "mix"])
@pytest.mark.parametrize("handler", [False, True])
def test_depth_banks_cannot_replace_row_projections(role, handler):
    from emperor.augmentations.adaptive_parameters._weights.depth_mapping import (
        DepthMappingHandlerConfig,
        DepthMappingLayerConfig,
    )
    from emperor.linears import LinearLayerConfig
    from tests.unit.test_attention_model_mixer import _mixer_config

    if handler:
        child = DepthMappingHandlerConfig(
            bias_flag=True,
            generator_depth=2,
            model_config=projection_stack_config(
                LinearLayerConfig(bias_flag=True), num_layers=2, hidden_dim=4
            ),
        )
    else:
        child = DepthMappingLayerConfig(bias_flag=True, generator_depth=2)
    if role in ("mix", "key_stack"):
        child = projection_stack_config(child, num_layers=1, hidden_dim=4)
    if role == "mix":
        cfg = _mixer_config(sequence_length=4, mixing_model_config=child)
    else:
        cfg = plain_config(SelfAttentionConfig, add_key_value_bias_flag=True)
        if role == "memory":
            cfg.source_memory_flag = True
            cfg.source_memory_config = memory_config()
            cfg.source_memory_config.model_config = child
        else:
            cfg.key_model_config = child
    state = torch.random.get_rng_state()
    with pytest.raises(TypeError, match="[Dd]epth"):
        cfg.build()
    assert torch.equal(state, torch.random.get_rng_state())


def test_weight_generator_cannot_silently_discard_its_adaptive_leaf():
    from emperor.augmentations.adaptive_parameters._weights.depth_mapping import (
        DepthMappingLayerConfig,
    )

    cfg = plain_config()
    template = default_adaptive_projection(hidden_dim=4, num_layers=2, bias_flag=False)
    layer = (
        template.adaptive_augmentation_config.weight_config.model_config.layer_config
    )
    layer.layer_model_config = default_adaptive_projection(hidden_dim=4, num_layers=2)
    cfg.key_model_config = template
    state = torch.random.get_rng_state()
    with pytest.raises(TypeError, match="LinearLayerConfig"):
        cfg.build()
    assert torch.equal(state, torch.random.get_rng_state())
    layer.layer_model_config = DepthMappingLayerConfig(
        bias_flag=True, generator_depth=2
    )
    model = cfg.build().eval()
    x = torch.randn(2, 5, 4, requires_grad=True)
    y, _, loss = model(x, x, x)
    assert y.isfinite().all() and loss is None
    assert torch.autograd.grad(y.square().sum(), x)[0].isfinite().all()


def test_mixer_scorer_sees_only_active_generator_controllers():
    from tests.unit.test_attention_model_mixer import (
        _mixer_config,
        _mixture_mixing_config,
    )

    template = _mixture_mixing_config(configured_dim=3, auxiliary_loss_weight=0.2)
    sampler = template.stack_config.layer_config.layer_model_config.sampler_config
    child = _dormant_bias_template()
    sampler.router_config.model_config.layer_config.layer_model_config = child
    cfg = _mixer_config(mixing_model_config=template)
    model = cfg.build().double().eval()
    x = torch.randn(2, 3, 4, dtype=torch.float64, requires_grad=True)
    y, _, loss = model(x, x, x)
    assert y.isfinite().all() and loss is not None
    assert torch.autograd.grad(loss, x)[0].isfinite().all()
    child.adaptive_augmentation_config.bias_config.model_config = None
    state = torch.random.get_rng_state()
    with pytest.raises(ValueError, match="auxiliary loss"):
        cfg.build()
    assert torch.equal(state, torch.random.get_rng_state())


@pytest.mark.parametrize("factor_mode", ["shared_parameter", "one_shared", "explicit"])
@pytest.mark.parametrize("local_default", [False, True])
def test_unused_factor_generator_does_not_create_projection_statistics(
    factor_mode, local_default
):
    from support.adaptive_generation import modulated_config

    cfg = plain_config()
    child = _dormant_bias_template()
    aug = child.adaptive_augmentation_config
    default = aug.model_config
    stack = aug.bias_config.model_config
    aug.bias_config = None
    if local_default:
        aug.model_config = None
    weight = modulated_config(
        input_dim=4,
        output_dim=4,
        coefficient_model_config=stack,
        model_config=default if local_default else None,
    )
    if factor_mode == "shared_parameter":
        weight.factor_source = adaptive.LowRankFactorSourceOptions.SHARED_PARAMETER
    elif factor_mode == "one_shared":
        weight.share_generator_flag = True
        weight.output_factor_model_config = stack
    else:
        weight.input_factor_model_config = stack
        weight.output_factor_model_config = stack
    aug.weight_config = weight
    cfg.key_model_config = child
    model = cfg.build().eval()
    x = torch.randn(2, 5, 4)
    static = torch.randn(4, 5, 2)
    y, _, loss = model(x, x, x, k_padding_mask=torch.ones(2, 5, dtype=torch.bool))
    assert not y.any() and loss is None
    assert model(x, x, x, static_k=static)[2] is None
    if factor_mode == "explicit":
        weight.output_factor_model_config = None
        state = torch.random.get_rng_state()
        with pytest.raises(ValueError, match="shared_halting_config"):
            cfg.build()
        assert torch.equal(state, torch.random.get_rng_state())


@pytest.mark.parametrize("inner", ["adaptive", "parametric", "rectangular_slots"])
def test_soft_mixer_binds_expert_and_slot_generator_before_allocating(inner):
    from tests.unit.test_attention_memory_contracts import _parametric_memory_child
    from tests.unit.test_attention_model_mixer import _mixer_config
    from tests.unit.test_expert_soft_moe import model_config as soft_model

    template = soft_model(dimension=4, layers=1)
    expert = template.stack_config.layer_config.layer_model_config
    child, generator = _component_template("bias")
    expert.expert_model_config.layer_config.layer_model_config = child
    if inner == "adaptive":
        generator.layer_config.layer_model_config = default_adaptive_projection(
            hidden_dim=4,
            num_layers=2,
        )
        reason = "LinearLayer"
    elif inner == "parametric":
        generator.layer_config = _parametric_memory_child(4, 4)
        reason = "LinearLayer"
    else:
        # The expert only sees square weights. Its scorer reuses the leaf
        # on a 4→6 projection to three experts with two slots each.
        expert.expert_model_config.num_layers = 1
        expert.expert_model_config.hidden_dim = 4
        expert.num_experts = 3
        child.adaptive_augmentation_config.mask_config = (
            adaptive.OuterProductMaskConfig(
                model_config=generator,
                mask_threshold=0.3,
                mask_floor=0.1,
                mask_surrogate_scale=1.0,
                share_generator_flag=True,
            )
        )
        reason = "share_generator_flag"
    cfg = _mixer_config(sequence_length=4, mixing_model_config=template)
    original = deepcopy(cfg)
    before = torch.random.get_rng_state()
    with pytest.raises((TypeError, ValueError), match=reason):
        cfg.build()
    assert cfg == original
    assert torch.equal(before, torch.random.get_rng_state())
