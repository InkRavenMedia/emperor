"""Sparse routing observes only the rows its visibility contract permits."""

from dataclasses import fields

import pytest
import torch

from emperor.attention import SparseTopKAttentionConfig
from emperor.attention._runtime import MultiHeadAttentionInputs
from emperor.attention._variants.mixture.validation import SparseTopKAttentionValidator
from emperor.sampler import BranchRouterConfig, CentroidRouterConfig, SignBalanceConfig
from tests.support.attention import (
    build_attention_config,
    make_mixture_of_experts_model_config,
    make_projection_model_config,
)
from tests.unit.test_attention_adaptive_grouping import grouped_projection_model_config
from tests.unit.test_halting import soft_config as soft_halting_config


def sparse_config(*, causal=False, expert_kv=False, top_k=2):
    return build_attention_config(
        SparseTopKAttentionConfig,
        batch_size=2,
        num_heads=2,
        embedding_dim=4,
        target_sequence_length=5,
        source_sequence_length=5,
        batch_first_flag=True,
        causal_attention_mask_flag=causal,
        use_kv_expert_models_flag=expert_kv,
        experts_num_experts=4,
        experts_top_k=top_k,
        experts_stack_num_layers=1,
    )


def nested_experts(cfg):
    nested = make_mixture_of_experts_model_config(
        4, 4, top_k=2, num_experts=4, expert_stack_num_layers=1, num_layers=1
    )
    cfg.experts_config.sampler_config.router_config.model_config = nested
    leaf = nested.stack_config.layer_config.layer_model_config
    leaf.weighted_parameters_flag = True
    return leaf


def use_branch(sampler):
    router = sampler.router_config
    sampler.normalize_probabilities_flag = True
    sampler.router_config = BranchRouterConfig(
        **{field.name: getattr(router, field.name) for field in fields(router)}
    )


def configure_coupling(cfg, kind):
    if kind == "capacity":
        cfg.experts_config.capacity_factor = 0.8
    elif kind == "branch":
        use_branch(cfg.experts_config.sampler_config)
    elif kind == "nested_branch":
        use_branch(nested_experts(cfg).sampler_config)
    else:
        nested_experts(cfg).capacity_factor = 0.8


@pytest.mark.parametrize("signed", [False, True])
def test_root_scorer_requires_independent_nonnegative_routes(signed):
    cfg = sparse_config(causal=True)
    if signed:
        cfg.experts_config.sampler_config.router_config = CentroidRouterConfig(
            num_experts=4, input_dim=4, noisy_topk_flag=False
        )
    else:
        use_branch(cfg.experts_config.sampler_config)
    reason = (
        "Sparse attention requires nonnegative gates."
        if signed
        else "Causal attention requires independent token routing."
    )
    before = torch.random.get_rng_state()
    with pytest.raises(ValueError) as error:
        cfg.build()
    assert str(error.value) == reason
    assert torch.equal(before, torch.random.get_rng_state())


def test_causal_capacity_reports_why_prefix_routing_is_unsafe():
    cfg = sparse_config(causal=True)
    configure_coupling(cfg, "capacity")
    with pytest.raises(ValueError) as error:
        cfg.build()
    assert str(error.value) == (
        "Causal sparse attention requires capacity_factor=0 because "
        "global assignment limits can change earlier tokens."
    )


def test_sparse_router_infers_width_without_mutating_the_template():
    cfg = sparse_config()
    router = cfg.experts_config.sampler_config.router_config
    router.input_dim = None
    cfg.query_key_projection_dim = 6
    model = cfg.build().eval()
    x = torch.randn(2, 5, 4)
    assert model(x, x, x)[0].shape == x.shape
    assert router.input_dim is None


@pytest.mark.parametrize("role", ["query_key_projection_dim", "value_projection_dim"])
def test_sparse_adaptive_expert_checks_query_and_reduction_widths_before_rng(role):
    from models._projection_model import default_adaptive_projection

    cfg = sparse_config()
    cfg.add_key_value_bias_flag = True
    setattr(cfg, role, 6)
    stack = cfg.experts_config.expert_model_config
    stack.hidden_dim = 4
    stack.layer_config.layer_model_config = default_adaptive_projection(
        hidden_dim=4, num_layers=2, bias_flag=False
    )
    before = torch.random.get_rng_state()
    with pytest.raises(ValueError) as error:
        cfg.build()
    input_dim, output_dim = (4, 6) if role == "query_key_projection_dim" else (6, 4)
    assert f"input_dim={input_dim}, output_dim={output_dim}" in str(error.value)
    assert torch.equal(before, torch.random.get_rng_state())


@pytest.mark.parametrize("role", ["key", "value", "expert"])
def test_sparse_kv_templates_require_complete_unambiguous_ownership(role):
    cfg = sparse_config(expert_kv=role == "expert")
    if role == "expert":
        cfg.projection_model_config = make_projection_model_config()
        reason = "Expert key/value projections require projection_model_config to be omitted."
    else:
        setattr(cfg, f"{role}_model_config", cfg.projection_model_config)
        cfg.projection_model_config = None
        reason = "Shared key/value projections require projection_model_config."
    with pytest.raises(ValueError) as error:
        cfg.build()
    assert str(error.value) == reason


def test_grouped_router_sees_tokens_before_unreduced_expert_rows():
    cfg = sparse_config()
    cfg.experts_config.compute_expert_mixture_flag = False
    router = cfg.experts_config.sampler_config.router_config
    router.model_config = grouped_projection_model_config()
    model = cfg.build().eval()
    x = torch.randn(2, 4, 4)
    assert model(x, x, x)[0].shape == x.shape


def test_sparse_grouping_error_identifies_the_routed_expert():
    cfg = sparse_config()
    cfg.experts_config.expert_model_config = grouped_projection_model_config()
    with pytest.raises(ValueError) as error:
        cfg.build()
    assert str(error.value).endswith(
        "at SparseTopKAttentionConfig.experts_config.expert_model_config."
        "layer_config.layer_model_config.adaptive_augmentation_config."
    )


@pytest.mark.parametrize("scorer", [False, True])
def test_sparse_routing_rejects_sequence_mixing_at_its_configuration_path(scorer):
    from emperor.compression import CompressionAxisOptions, CompressionConfig

    cfg = sparse_config()
    experts = cfg.experts_config
    if scorer:
        stack = experts.sampler_config.router_config.model_config
        path = "sampler_config.router_config.model_config"
    else:
        stack = experts.expert_model_config
        path = "expert_model_config"
    stack.compression_config = CompressionConfig(
        axis=CompressionAxisOptions.SEQUENCE, max_slots=2
    )
    before = torch.random.get_rng_state()
    with pytest.raises(ValueError) as error:
        cfg.build()
    assert str(error.value).startswith(
        f"experts_config.{path}.compression_config cannot mix sequences"
    )
    assert torch.equal(before, torch.random.get_rng_state())


@pytest.mark.parametrize("kind", ["nested_branch", "nested_capacity"])
def test_causal_routing_rejects_coupled_scorers_before_bias_initialization(kind):
    cfg = sparse_config(causal=True)
    cfg.add_key_value_bias_flag = True
    configure_coupling(cfg, kind)
    before = torch.random.get_rng_state()
    with pytest.raises(ValueError, match=r"router_config\.model_config"):
        cfg.build()
    assert torch.equal(before, torch.random.get_rng_state())


@pytest.mark.parametrize("training", [True, False])
def test_pointwise_nested_scorer_preserves_prefix_and_batch_isolation(training):
    torch.manual_seed(13)
    cfg = sparse_config(causal=True)
    nested_experts(cfg)
    model = cfg.build().train(training)
    x = torch.randn(2, 5, 4, requires_grad=True)
    original = model(x, x, x)[0]
    changed = x.detach().clone()
    changed[0, 3:] += 2
    changed[1] -= 2
    after = model(changed, changed, changed)[0]
    torch.testing.assert_close(original[0, :3], after[0, :3], rtol=0, atol=0)
    assert not torch.equal(original[0, 3:], after[0, 3:])
    gradient = torch.autograd.grad(original[0, :3].square().sum(), x)[0]
    assert gradient[0, :3].count_nonzero() > 0
    assert gradient[0, 3:].count_nonzero() == gradient[1].count_nonzero() == 0


@pytest.mark.parametrize(
    "kind", ["branch", "capacity", "nested_branch", "nested_capacity"]
)
@pytest.mark.parametrize("target, source", [(5, 4), (3, 5), (5, 5)])
def test_hard_exclusions_block_global_routing_before_projection(kind, target, source):
    cfg = sparse_config()
    configure_coupling(cfg, kind)
    model = cfg.build()
    q, kv = torch.randn(2, target, 4), torch.randn(2, source, 4)
    triangle = torch.ones(target, source, dtype=torch.bool).triu(1)
    per_head = torch.zeros(4, target, source)
    per_head[1, 0, 1] = -torch.inf
    remedy = "capacity_factor=0" if kind == "capacity" else "independent token routing"
    calls = []
    with model.projector.sampler.router.register_forward_pre_hook(
        lambda _module, args: calls.append(args[0])
    ):
        for mask in (triangle, per_head):
            with pytest.raises(ValueError) as error:
                model.validate_attention_masks(q, kv, None, mask)
            assert str(error.value) == f"Hard attention exclusions require {remedy}."
            with pytest.raises(
                ValueError, match="capacity_factor|independent token routing"
            ):
                model(q, kv, kv, attention_mask=mask)
    assert calls == []
    for mask in (
        torch.zeros_like(triangle),
        torch.ones_like(triangle),
        -0.75 * triangle,
    ):
        out, _, _ = model(q, kv, kv, attention_mask=mask)
        assert torch.isfinite(out).all()


def test_capacity_mask_allows_total_exclusion_only_without_other_sources():
    blocked = torch.ones(3, 3, dtype=torch.bool)
    SparseTopKAttentionValidator.validate_masked_capacity(blocked)
    blocked[1, 1] = False
    with pytest.raises(ValueError, match="capacity_factor=0"):
        SparseTopKAttentionValidator.validate_masked_capacity(blocked)


def test_inherited_query_exclusions_leave_cross_sources_visible_to_coupled_routes():
    cfg = sparse_config()
    configure_coupling(cfg, "branch")
    model = cfg.build()
    q, source = torch.randn(2, 3, 4), torch.randn(2, 5, 4)
    with pytest.raises(ValueError) as error:
        model.validate_attention_masks(
            q,
            source,
            None,
            None,
            query_attention_mask=torch.ones(3, 3, dtype=torch.bool),
        )
    assert (
        str(error.value)
        == "Hard attention exclusions require independent token routing."
    )
    with pytest.raises(ValueError) as error:
        model(q, source, source, query_padding_mask=torch.ones(2, 3, dtype=torch.bool))
    assert str(error.value) == (
        "Padded cross-attention queries require independent token routing and capacity_factor=0."
    )


@pytest.mark.parametrize(
    "kind", ["branch", "capacity", "nested_branch", "nested_capacity"]
)
@pytest.mark.parametrize("expert_kv", [False, True])
def test_coupled_self_queries_cannot_use_padded_rows(kind, expert_kv):
    cfg = sparse_config(expert_kv=expert_kv)
    configure_coupling(cfg, kind)
    model = cfg.build()
    x = torch.randn(2, 5, 4)
    padding = torch.tensor([[False] * 4 + [True], [False] * 5])
    for mask in (
        padding,
        torch.zeros_like(padding, dtype=x.dtype).masked_fill(padding, -torch.inf),
    ):
        with pytest.raises(ValueError) as error:
            model.validate_attention_masks(x, x, mask, None)
        assert str(error.value) == (
            "Padded self-attention requires independent token routing and capacity_factor=0."
        )
        with pytest.raises(
            ValueError, match="capacity_factor|independent token routing"
        ):
            model(x, x, x, mask)
    assert torch.isfinite(model(x, x, x, torch.zeros_like(padding))[0]).all()
    if not expert_kv:
        q = torch.randn(2, 3, 4)
        assert model(q, x, x, padding)[0].shape == q.shape


@pytest.mark.parametrize(
    "field",
    [
        "switch_loss_weight",
        "coefficient_of_variation_loss_weight",
        "zero_centred_loss_weight",
        "mutual_information_loss_weight",
    ],
)
def test_nested_scoring_loss_cannot_be_silently_discarded(field):
    cfg = sparse_config()
    setattr(nested_experts(cfg).sampler_config, field, 0.1)
    before = torch.random.get_rng_state()
    with pytest.raises(ValueError, match=r"router_config\.model_config"):
        cfg.build()
    assert torch.equal(before, torch.random.get_rng_state())


def test_unsupported_mutual_information_is_rejected_before_sampling():
    cfg = sparse_config()
    cfg.experts_config.sampler_config.switch_loss_weight = 0.1
    cfg.experts_config.sampler_config.mutual_information_loss_weight = 0.1
    before = torch.random.get_rng_state()
    with pytest.raises(ValueError, match="mutual_information_loss_weight"):
        cfg.build()
    assert torch.equal(before, torch.random.get_rng_state())


def test_scoring_stack_rejects_a_ponder_penalty_before_initialization():
    cfg = sparse_config()
    stack = cfg.experts_config.sampler_config.router_config.model_config
    stack.hidden_dim = 4
    stack.layer_config.halting_config = soft_halting_config(ponder_cost_weight=0.1)
    before = torch.random.get_rng_state()
    with pytest.raises(
        ValueError, match=r"router_config\.model_config.*halting_config"
    ):
        cfg.build()
    assert torch.equal(before, torch.random.get_rng_state())


def penalized_layer(*, expert_kv=False, top_k=2):
    cfg = sparse_config(expert_kv=expert_kv, top_k=top_k)
    sampler = cfg.experts_config.sampler_config
    sampler.router_config.model_config = make_projection_model_config()
    sampler.switch_loss_weight = 0.1
    sampler.zero_centred_loss_weight = 0.2
    return cfg.build().double()


def project_shared_rows(model, x, **masks):
    inputs = MultiHeadAttentionInputs(query=x, key=x, value=x, **masks)
    prepared, _ = model.masks.prepare_masks(model.resolve_input_layout(inputs))
    return model.projector.compute_qkv_projections(prepared)


@pytest.mark.parametrize(
    "expert_kv, ponder", [(True, False), (True, True), (False, True)]
)
def test_hidden_query_keeps_its_route_for_live_sources_or_expert_statistics(
    expert_kv, ponder
):
    from tests.unit.test_halting import stick_config

    cfg = sparse_config(expert_kv=expert_kv)
    cfg.experts_config.sampler_config.router_config.model_config = (
        make_projection_model_config()
    )
    if ponder:
        stack = make_projection_model_config(4, 4)
        stack.layer_config.halting_config = stick_config(ponder_cost_weight=0.2)
        cfg.experts_config.expert_model_config = stack
    model = cfg.build().half().eval()
    weight, bias = model.projector.sampler.router.parameters()
    with torch.no_grad():
        weight.copy_(torch.eye(4))
        bias.zero_()
    x = torch.tensor([3.0, 2.0, 1.0, 0.0], dtype=torch.float16).expand(2, 5, 4)
    mask = torch.zeros(5, 5, dtype=torch.bool)
    mask[2] = True
    if ponder:
        # Neither edge is live, but the expert controller still observes this row.
        mask[:, 2] = True
    full = project_shared_rows(model, x).projection_state.routing
    hidden = project_shared_rows(model, x, attention_mask=mask).projection_state.routing
    torch.testing.assert_close(hidden.indices, full.indices)
    torch.testing.assert_close(hidden.probabilities, full.probabilities)


def test_sparse_source_memory_skips_wholly_padded_chunks_in_every_branch():
    from tests.unit.test_attention_source_memory import source_memory_config

    cfg = sparse_config(expert_kv=True)
    cfg.source_memory_flag = True
    cfg.source_memory_config = source_memory_config(2)
    model = cfg.build().eval()
    memory = model.projector.source_memory
    with torch.no_grad():
        memory.model.bias_params.fill_(2.0)
    x = torch.randn(2, 5, 4)
    padding = torch.tensor([[True, True, False, True, False], [False] * 4 + [True]])
    projected = project_shared_rows(model, x, key_padding_mask=padding)
    expected, _ = memory.generate_source_memory(x, excluded_token_mask=padding)
    chunks = expected.transpose(0, 1).unsqueeze(2).expand(-1, -1, 2, -1)
    torch.testing.assert_close(projected.key[5:], chunks)
    torch.testing.assert_close(projected.value[5:], chunks)


def test_completely_padded_sources_preserve_each_penalized_projection_backward():
    from tests.unit.test_attention_projection_roles import _penalized_expert

    cfg = sparse_config()
    cfg.key_model_config, _ = _penalized_expert()
    cfg.value_model_config, _ = _penalized_expert()
    model = cfg.build()
    x = torch.randn(2, 5, 4)
    projected = project_shared_rows(
        model, x, key_padding_mask=torch.ones(2, 5, dtype=torch.bool)
    )
    state = projected.projection_state
    assert state.routing.probabilities.shape == state.routing.indices.shape == (0, 2)
    assert state.routing.indices.dtype == torch.long
    assert state.auxiliary_loss.item() == 0
    state.auxiliary_loss.backward()
    for projection in (model.projector.key_model, model.projector.value_model):
        gradients = [p.grad for p in projection.parameters() if p.grad is not None]
        assert gradients and all(not g.any() for g in gradients)


def test_sparse_routing_distinguishes_missing_indices_from_missing_assignments():
    with pytest.raises(RuntimeError) as error:
        SparseTopKAttentionValidator.validate_route_indices(None)
    assert str(error.value) == "Sparse attention requires indexed expert routes."
    with pytest.raises(RuntimeError) as error:
        SparseTopKAttentionValidator.validate_query_assignments(None)
    assert str(error.value) == "Sparse attention output requires the query assignments."


def penalty_oracle(rows, weight, bias, top_k):
    logits = rows @ weight + bias
    probabilities = logits.softmax(-1)
    picks = probabilities.argsort(descending=True)[:, :top_k]
    counts = torch.bincount(picks.flatten(), minlength=4)
    frequencies = counts.float() / picks.numel()
    switch = 4 * (probabilities.mean(0) * frequencies).sum()
    centred = logits.logsumexp(-1).square().mean()
    return 0.1 * switch + 0.2 * centred


@pytest.mark.parametrize("expert_kv", [False, True])
@pytest.mark.parametrize("top_k", [1, 2])
@pytest.mark.parametrize("training", [False, True])
def test_padding_is_absent_from_dispatch_and_penalties(expert_kv, top_k, training):
    torch.manual_seed(7)
    model = penalized_layer(expert_kv=expert_kv, top_k=top_k).train(training)
    x = torch.randn(2, 5, 4, dtype=torch.float64, requires_grad=True)
    padding = torch.tensor(
        [[True, False, False, False, True], [False, True, False, True, False]]
    )
    active = x.transpose(0, 1)[~padding.T]
    calls = []
    router = model.projector.sampler.router
    with (
        router.register_forward_pre_hook(lambda _module, args: calls.append(args[0])),
        model.projector.query_model.register_forward_pre_hook(
            lambda _module, args: calls.append(args[0])
        ),
    ):
        out, weights, loss = model(x, x, x, padding)
    assert weights is None and len(calls) == 2
    for rows in calls:
        torch.testing.assert_close(rows, active)
    assert out[padding].count_nonzero() == 0
    weight, bias = router.parameters()
    expected = penalty_oracle(active, weight, bias, top_k)
    torch.testing.assert_close(loss, expected, rtol=1e-12, atol=1e-12)
    leaves = (x, weight, bias)
    actual_gradients = torch.autograd.grad(loss, leaves, retain_graph=True)
    oracle_gradients = torch.autograd.grad(expected, leaves)
    torch.testing.assert_close(
        actual_gradients, oracle_gradients, rtol=1e-12, atol=1e-12
    )
    assert actual_gradients[0][padding].count_nonzero() == 0
    changed = x.detach().masked_fill(padding[..., None], 10.0)
    additive = x.new_zeros(padding.shape).masked_fill(padding, -torch.inf)
    after, _, changed_loss = model(changed, changed, changed, additive)
    torch.testing.assert_close((out, loss), (after, changed_loss), rtol=0, atol=0)
    for sample, excluded, result in zip(x, padding, out, strict=True):
        tokens = sample[~excluded]
        torch.testing.assert_close(
            result[~excluded], model(tokens, tokens, tokens)[0], rtol=1e-12, atol=1e-12
        )
    objective = (out * torch.randn_like(out)).sum() + loss
    gradient = torch.autograd.grad(objective, x)[0]
    assert gradient[padding].count_nonzero() == 0
    assert gradient[~padding].count_nonzero() > 0


@pytest.mark.parametrize("expert_kv", [False, True])
def test_completely_padded_queries_have_zero_penalty_and_clear_previous_route(
    expert_kv,
):
    model = penalized_layer(expert_kv=expert_kv)
    x = torch.randn(2, 5, 4, dtype=torch.float64, requires_grad=True)
    previous = model(x, x, x)
    mask = torch.ones(2, 5, dtype=torch.bool)
    out, weights, loss = model(x, x, x, mask)
    assert weights is None and torch.isfinite(out).all()
    assert out.count_nonzero() == loss.count_nonzero() == 0
    assert model.projector.sampler.get_auxiliary_loss().item() == 0
    assert torch.autograd.grad(out.sum(), x, retain_graph=True)[0].count_nonzero() == 0
    assert torch.autograd.grad(loss, x)[0].count_nonzero() == 0
    torch.testing.assert_close(model(x, x, x), previous)


def test_padding_does_not_update_routing_balance_statistics():
    cfg = sparse_config(top_k=1)
    sampler = cfg.experts_config.sampler_config
    sampler.balancing_config = SignBalanceConfig(gain=0.1)
    sampler.router_config.model_config = make_projection_model_config()
    model = cfg.build()
    router = model.projector.sampler.router
    weight, bias = router.parameters()
    with torch.no_grad():
        weight.copy_(torch.eye(4))
        bias.zero_()
    x = torch.zeros(2, 5, 4)
    x[:, 0, 0] = 2.0
    x[:, 1:, 1] = 2.0
    mask = torch.tensor([[False] + [True] * 4] * 2)
    model(x, x, x, mask)
    # Only expert 0 received a valid query, so the three others need a boost.
    actual = model.projector.sampler.sampler_model.balance.bias
    torch.testing.assert_close(actual, torch.tensor([-0.1, 0.1, 0.1, 0.1]))


def test_cross_attention_padding_does_not_remove_queries():
    model = penalized_layer()
    q = torch.randn(2, 3, 4, dtype=torch.float64)
    kv = torch.randn(2, 5, 4, dtype=torch.float64)
    padding = torch.tensor(
        [[True, False, False, False, True], [False, True, False, True, False]]
    )
    _, _, loss = model(q, kv, kv, padding)
    weight, bias = model.projector.sampler.router.parameters()
    expected = penalty_oracle(q.transpose(0, 1).flatten(0, 1), weight, bias, 2)
    torch.testing.assert_close(loss, expected, rtol=1e-12, atol=1e-12)
    # Static K/V select a separate source even if the three dynamic inputs alias.
    static = torch.randn(4, 5, 2, dtype=torch.float64)
    _, _, static_loss = model(q, q, q, padding, static_k=static, static_v=static)
    torch.testing.assert_close(static_loss, expected, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("issue", ["unreduced", "external"])
def test_nested_scorer_requires_token_shaped_internally_routed_output(issue):
    from emperor.experts import RoutingInitializationMode

    cfg = sparse_config()
    leaf = nested_experts(cfg)
    if issue == "unreduced":
        leaf.compute_expert_mixture_flag = False
    else:
        leaf.routing_initialization_mode = RoutingInitializationMode.DISABLED
        leaf.sampler_config = None
    before = torch.random.get_rng_state()
    with pytest.raises(ValueError, match=r"router_config\.model_config"):
        cfg.build()
    assert torch.equal(before, torch.random.get_rng_state())


@pytest.mark.parametrize("expert_kv", [False, True])
def test_empty_router_backward_with_plain_inputs(expert_kv):
    model = penalized_layer(expert_kv=expert_kv)
    x = torch.rand(2, 5, 4, dtype=torch.float64)
    out, _, loss = model(x, x, x, torch.ones(2, 5, dtype=torch.bool))
    assert loss.requires_grad and out.requires_grad
    (out.sum() + loss).backward()
    assert any(p.grad is not None for p in model.parameters())
    assert all(p.grad is None or not p.grad.any() for p in model.parameters())


@pytest.mark.parametrize("role", ["sparse", "query", "output"])
@pytest.mark.parametrize("failure", ["input_dim", "output_dim", "bias_flag"])
def test_router_geometry_is_bound_before_building_sibling_projections(role, failure):
    from dataclasses import replace

    from emperor.linears import LinearLayerConfig
    from tests.unit.test_attention_projection_roles import (
        _penalized_expert,
        plain_config,
    )

    if role == "sparse":
        config = sparse_config()
        leaf = config.experts_config
    else:
        template, leaf = _penalized_expert()
        config = replace(plain_config(), **{role + "_model_config": template})
    config.add_key_value_bias_flag = True
    router = leaf.sampler_config.router_config
    if failure == "bias_flag":
        router.model_config = LinearLayerConfig()
    else:
        router.model_config = make_mixture_of_experts_model_config(
            7 if failure == "input_dim" else 4,
            8 if failure == "output_dim" else leaf.num_experts,
            num_experts=4,
            top_k=2,
            expert_stack_num_layers=1,
            num_layers=1,
        )
        router.model_config.stack_config.layer_config.layer_model_config.weighted_parameters_flag = True

    before = torch.random.get_rng_state()
    with pytest.raises(ValueError, match=failure):
        config.build()
    assert torch.equal(before, torch.random.get_rng_state())


@pytest.mark.parametrize("kind", ["branch", "capacity", "nested_capacity"])
@pytest.mark.parametrize("by_sample", [False, True])
def test_hidden_sample_or_head_cannot_compete_with_visible_cross_rows(kind, by_sample):
    cfg = sparse_config()
    configure_coupling(cfg, kind)
    layer = cfg.build()
    q, source = torch.randn(2, 4, 4), torch.randn(2, 5, 4)
    pair = torch.zeros(4, 4, 5, dtype=torch.bool)
    if by_sample:
        pair[:2] = True
    else:
        pair[::2] = True
    for mask in (
        pair,
        torch.zeros_like(pair, dtype=q.dtype).masked_fill(pair, -torch.inf),
    ):
        with pytest.raises(
            ValueError, match="capacity_factor|independent token routing"
        ):
            layer.validate_attention_masks(q, source, None, mask)
        with pytest.raises(
            ValueError, match="capacity_factor|independent token routing"
        ):
            layer(q, source, source, attention_mask=mask)


@pytest.mark.parametrize("extra", ["zero_attention_flag", "add_key_value_bias_flag"])
@pytest.mark.parametrize("kind", ["capacity", "nested_capacity", "branch"])
def test_all_hidden_token_edges_still_leave_synthetic_sources_visible(extra, kind):
    cfg = sparse_config()
    configure_coupling(cfg, kind)
    setattr(cfg, extra, True)
    layer = cfg.build().eval()
    target, source = torch.randn(2, 4, 4), torch.randn(2, 5, 4)
    mask = torch.ones(4, 5, dtype=torch.bool)
    with pytest.raises(ValueError, match="capacity_factor|independent token routing"):
        layer.validate_attention_masks(target, source, None, mask)
    with pytest.raises(ValueError, match="capacity_factor|independent token routing"):
        layer(target, source, source, attention_mask=mask)


@pytest.mark.parametrize("expert_kv", [False, True])
def test_query_penalty_and_compact_sources_keep_distinct_visibility(expert_kv):
    torch.manual_seed(267)
    model = penalized_layer(expert_kv=expert_kv).eval()
    x = torch.randn(2, 5, 4, dtype=torch.float64, requires_grad=True)
    padding = torch.tensor(
        [[True, False, False, False, True], [False, True, False, True, False]]
    )
    pair = torch.zeros(5, 5, dtype=torch.bool)
    pair[:, 2] = True
    pair[1, 0] = True
    out, _, loss = model(x, x, x, padding, pair)
    weight, bias = model.projector.sampler.router.parameters()
    expected = penalty_oracle(x.transpose(0, 1)[~padding.T], weight, bias, 2)
    torch.testing.assert_close(loss, expected, rtol=1e-12, atol=1e-12)
    leaves = (x, weight, bias)
    torch.testing.assert_close(
        torch.autograd.grad(loss, leaves, retain_graph=True),
        torch.autograd.grad(expected, leaves),
        rtol=1e-12,
        atol=1e-12,
    )
    gradient = torch.autograd.grad(out[:, 2].square().sum(), x)[0]
    assert gradient[:, 2].count_nonzero() and not gradient[padding].count_nonzero()
    for sample, excluded, result in zip(x, padding, out, strict=True):
        tokens = sample[~excluded]
        compact = pair[~excluded][:, ~excluded]
        expected = model(tokens, tokens, tokens, attention_mask=compact)[0]
        torch.testing.assert_close(result[~excluded], expected, atol=1e-12, rtol=1e-12)


@pytest.mark.parametrize("expert_kv", [False, True])
@pytest.mark.parametrize("hide_column", [False, True])
def test_pair_mask_keeps_unpadded_sampler_inputs_and_penalties(expert_kv, hide_column):
    torch.manual_seed(614)
    layer = penalized_layer(expert_kv=expert_kv).half().eval()
    x = torch.randn(2, 5, 4, dtype=torch.float16, requires_grad=True)
    padding = torch.tensor(
        [[True, False, False, False, True], [False, True, False, True, False]]
    )
    pair = torch.zeros(8, 5, 5, dtype=torch.bool)
    pair[:, 2, :] = True
    if hide_column:
        pair[:, :, 2] = True
    router = layer.projector.sampler.router
    received = []
    with router.register_forward_pre_hook(
        lambda _module, args: received.append(args[0])
    ):
        out, _, loss = layer(x, x, x, padding, pair)
    assert out.isfinite().all() and len(received) == 1
    torch.testing.assert_close(
        received[0], x.transpose(0, 1)[~padding.T], atol=0, rtol=0
    )
    control = layer(x, x, x, padding)[2]
    leaves = (x, *router.parameters())
    torch.testing.assert_close(loss, control, atol=0, rtol=0)
    torch.testing.assert_close(
        torch.autograd.grad(loss, leaves),
        torch.autograd.grad(control, leaves),
        atol=0,
        rtol=0,
    )


@pytest.mark.parametrize("padded", [False, True])
def test_hidden_source_does_not_change_expert_kv_ponder_losses_or_gradients(padded):
    from tests.unit.test_halting import stick_config

    torch.manual_seed(614)
    cfg = sparse_config(expert_kv=True)
    stack = make_projection_model_config(4, 4, True)
    stack.layer_config.halting_config = stick_config(ponder_cost_weight=0.2)
    cfg.experts_config.expert_model_config = stack
    layer = cfg.build().double().eval()
    x = torch.randn(2, 5, 4, dtype=torch.float64, requires_grad=True)
    pad = (
        torch.tensor(
            [[True, False, False, False, True], [False, True, False, True, False]]
        )
        if padded
        else None
    )
    blocked = torch.zeros(5, 5, dtype=torch.bool)
    blocked[:, 2] = True
    output_terms = []

    def observe(_module, _args, result):
        output_terms.append(result[2])

    def inputs_only(mask):
        # The output expert sees a different aggregate. Remove its actual
        # term to compare the three input objectives and the gate derivatives.
        output, _, loss = layer(x, x, x, pad, mask)
        assert output.isfinite().all() and loss is not None
        objective = loss - output_terms.pop()
        parameters = [
            p
            for owner in (
                layer.projector.query_model,
                layer.projector.key_model,
                layer.projector.value_model,
            )
            for p in owner.parameters()
        ]
        gradients = torch.autograd.grad(objective, [x, *parameters], allow_unused=True)
        assert any(g is not None and g.any() for g in gradients[1:])
        return objective, gradients

    with layer.projector.output_model.register_forward_hook(observe):
        reference = inputs_only(None)
        torch.testing.assert_close(
            inputs_only(blocked), reference, atol=1e-14, rtol=1e-14
        )
