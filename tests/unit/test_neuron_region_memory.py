"""Keep ViT attention source memory trainable between a neuron's full updates."""

from copy import deepcopy
from dataclasses import replace

import pytest
import torch

from emperor.attention import AttentionSourceMemoryConfig, SoftMixtureAttentionConfig
from emperor.neuron import NeuronRegionConfig
from emperor.neuron._cluster.usage import NeuronUsage
from emperor.transformer import TransformerEncoderLayerState
from unit.test_neuron_region_encoders import expert_counts, vit_config
from unit.test_neuron_region_students import choose_route, has_gradient


def memory_config(*, train_attention_source_memory=True, **options):
    config = vit_config(
        experts=2,
        stack_num_layers=1,
        cluster_x_axis_total_neurons=2,
        cluster_max_steps=2,
        cluster_halting_flag=False,
        attn_source_memory_flag=True,
        attn_source_memory_chunk_size=2,
        attn_source_memory_grouping_method="AttentionGroupingConfig",
        attn_source_memory_grouping_model_option="LINEAR",
        attn_source_memory_grouping_model_bias_flag=False,
        attn_source_memory_model_option="LINEAR",
        **options,
    )
    grid = config.experiment_config.encoder_config
    grid.nucleus_regions = (
        NeuronRegionConfig(
            minimum=(2, 1, 1),
            maximum=(2, 1, 1),
            nucleus_config=grid.neuron_config.nucleus_config,
            freeze_after_batches=1,
            update_interval_batches=2,
            train_attention_source_memory=train_attention_source_memory,
        ),
    )
    return grid


def memory_cluster(**options):
    grid = memory_config(**options)
    cluster = grid.build().train()
    core, site = cluster.cluster.values()
    with torch.no_grad():
        # Visit C, then A twice to exercise both A's encoder and its terminal.
        choose_route(cluster.entry_sampler, 0)
        for sender in (core, site):
            route = sender.terminal.neuron_connections.tolist().index([2, 1, 1])
            choose_route(sender.terminal.sampler, route)
    memory_type = AttentionSourceMemoryConfig().registry_owner()
    (memory,) = (m for m in site.nucleus.modules() if isinstance(m, memory_type))
    return cluster, core, site, memory


@pytest.mark.training
def test_frozen_vit_updates_only_source_memory_and_keeps_other_adamw_state() -> None:
    cluster, core, site, memory = memory_cluster(
        attention_option="SoftMixtureAttentionConfig",
        attention_soft_moe_num_experts=2,
    )
    assert expert_counts(site) == {2}
    attention_type = SoftMixtureAttentionConfig().registry_owner()
    assert any(isinstance(m, attention_type) for m in site.nucleus.modules())
    optimizer = torch.optim.AdamW(cluster.parameters(), lr=0.01, weight_decay=0.1)
    learned = set(memory.context.parameters()) | set(memory.model.parameters())
    ordinary = set(site.parameters()) - learned
    assert set(memory.context.parameters()) and set(memory.model.parameters())
    # Full updates at N and N+k. Resume before batch four, which would freeze.
    for batch in range(1, 5):
        if batch == 4:
            cluster.resume_updates(2, 1, 1)
        optimizer.zero_grad(set_to_none=True)
        state = TransformerEncoderLayerState(torch.randn(2, 5, 8))
        cluster(state).hidden.square().mean().backward()
        assert site.processed_batches.item() == batch
        assert has_gradient(core.nucleus)
        assert all(
            p.grad is not None and p.grad.isfinite().all() and p.grad.abs().any()
            for p in learned
        )
        if batch == 2:
            assert all(p.grad is None for p in ordinary)
            saved_state = {p: deepcopy(optimizer.state[p]) for p in ordinary}
        else:
            assert all(p.grad is not None for p in ordinary)
        before = {p: p.detach().clone() for p in site.parameters()}
        optimizer.step()
        changed = {p for p, old in before.items() if not torch.equal(p, old)}
        assert learned <= changed
        if batch == 2:
            assert changed == learned
            for p in ordinary:
                torch.testing.assert_close(
                    optimizer.state[p], saved_state[p], rtol=0, atol=0
                )
        else:
            assert changed & set(site.terminal.parameters())
            assert changed & (set(site.nucleus.parameters()) - learned)


@torch.no_grad()
def test_frozen_memory_rows_follow_the_current_input() -> None:
    cluster, _, site, memory = memory_cluster()
    site.processed_batches.fill_(1)
    tokens = torch.randn(2, 5, 8)
    changed = tokens.clone()
    changed[0] = -tokens[0]
    rows = []
    with memory.register_forward_hook(
        lambda _, args, out: rows.append(out[0].reshape(3, 2, 8).clone())
    ):
        for inputs in (tokens, changed, tokens):
            cluster(TransformerEncoderLayerState(inputs))
    # Each first visit emits three chunks per example, then A is revisited.
    assert len(rows) == 6
    original, different, repeated = rows[::2]
    assert not torch.equal(original[:, 0], different[:, 0])
    torch.testing.assert_close(original[:, 1], different[:, 1])
    torch.testing.assert_close(original, repeated)


def test_memory_policy_restore_preserves_usage_and_full_freeze_stays_distinct():
    cluster, _, site, _ = memory_cluster()
    state = TransformerEncoderLayerState(torch.randn(2, 5, 8))
    cluster(state)
    assert site.processed_batches.item() == 1
    saved = deepcopy(cluster.state_dict())
    restored, _, recovered, memory = memory_cluster()
    restored.load_state_dict(saved, strict=True)
    assert recovered.processed_batches.item() == 1
    expected = cluster(state)
    actual = restored(state)
    torch.testing.assert_close(actual.hidden, expected.hidden)
    actual.hidden[..., 0].sum().backward()
    assert has_gradient(memory.context) and has_gradient(memory.model)
    assert all(
        p.grad is None for p in set(recovered.parameters()) - set(memory.parameters())
    )

    # An omitted or false exception retains the ordinary full freeze, even
    # when the active model contains learned attention source memory.
    ordinary, _, full_freeze, _ = memory_cluster(train_attention_source_memory=None)
    full_freeze.processed_batches.fill_(1)
    with pytest.raises(RuntimeError, match="nucleus regions"):
        ordinary.load_state_dict(saved, strict=False)
    explicit = memory_config(train_attention_source_memory=False).build()
    explicit.load_state_dict(ordinary.state_dict(), strict=True)
    explicit(state).hidden[..., 0].sum().backward()
    assert all(p.grad is None for p in explicit.cluster["neuron_2_1_1"].parameters())


def test_independent_student_and_manually_frozen_memory_parameters_are_respected():
    cluster, _, site, memory = memory_cluster()
    site.processed_batches.fill_(1)
    student = site.attach_student(site.cfg.nucleus_config)
    state = TransformerEncoderLayerState(torch.randn(2, 5, 8))
    site.imitation_loss(state).backward()
    assert has_gradient(student)
    student_grads = [
        None if p.grad is None else p.grad.clone() for p in student.parameters()
    ]
    frozen = memory.model.bias_params
    frozen.requires_grad_(False)
    frozen.grad = torch.ones_like(frozen)
    cluster(state).hidden[..., 0].sum().backward()
    assert not frozen.requires_grad and frozen.grad is None
    assert has_gradient(memory.context) and has_gradient(memory.model)
    torch.testing.assert_close([p.grad for p in student.parameters()], student_grads)
    assert all(p.grad is None for p in site.terminal.parameters())


@pytest.mark.parametrize("role", ["terminal", "other_site", "student", "entry"])
def test_conflicting_registered_owners_fail_before_mutation(role):
    cluster, core, site, memory = memory_cluster()
    site.processed_batches.fill_(1)
    if role == "student":
        other = site.attach_student(site.cfg.nucleus_config)
    else:
        other = {
            "terminal": site.terminal,
            "other_site": core.nucleus,
            "entry": cluster.entry_sampler,
        }[role]
    shared = memory.model.weight_params
    other.register_parameter("alias", shared)
    before = [p.requires_grad for p in cluster.parameters()]
    shared.grad = torch.ones_like(shared)
    with pytest.raises(ValueError, match="shar"):
        cluster(TransformerEncoderLayerState(torch.randn(2, 5, 8)))
    assert [p.requires_grad for p in cluster.parameters()] == before
    assert site.processed_batches.item() == 1
    assert shared.grad.eq(1).all()
    del other.alias
    cluster(TransformerEncoderLayerState(torch.randn(2, 5, 8))).hidden[
        ..., 0
    ].sum().backward()
    assert site.processed_batches.item() == 2 and has_gradient(memory)


@pytest.mark.parametrize(
    "change,error,match",
    [
        ({"freeze_after_batches": None}, ValueError, "freeze_after_batches"),
        ({"detach_frozen_output": True}, ValueError, "detach_frozen_output"),
        ({"train_attention_source_memory": 1}, TypeError, "bool"),
        (
            {"freeze_after_batches": None, "detach_frozen_output": True},
            ValueError,
            "freeze_after_batches",
        ),
    ],
)
def test_invalid_memory_policy(change, error, match):
    cfg = memory_config()
    region = replace(cfg.nucleus_regions[0], update_interval_batches=None, **change)
    cfg.nucleus_regions = (region,)
    before = deepcopy(cfg.nucleus_regions)
    rng = torch.random.get_rng_state()
    with pytest.raises(error, match=match):
        cfg.build()
    torch.testing.assert_close(torch.random.get_rng_state(), rng)
    assert cfg.nucleus_regions == before


def test_only_the_active_nucleus_can_supply_attention_memory():
    cfg = memory_config()
    cfg.initial_x_axis_total_neurons = 1
    region = cfg.nucleus_regions[0]
    without_memory = vit_config(2).experiment_config.encoder_config
    cfg.nucleus_regions = (
        replace(
            region,
            nucleus_config=without_memory.neuron_config.nucleus_config,
            student_config=region.nucleus_config,
            student_after_batches=1,
        ),
    )
    with pytest.raises(ValueError, match="active nucleus"):
        cfg.build()


def test_missing_live_memory_fails_before_disabling_any_parameters():
    cluster, _, site, memory = memory_cluster()
    site.processed_batches.fill_(1)
    projector = next(
        m for m in site.nucleus.modules() if getattr(m, "source_memory", None) is memory
    )
    projector.source_memory = None
    flags = [p.requires_grad for p in site.parameters()]
    with pytest.raises(ValueError, match="no attention source memory parameters"):
        cluster(TransformerEncoderLayerState(torch.randn(2, 5, 8)))
    assert site.processed_batches.item() == 1
    assert flags == [p.requires_grad for p in site.parameters()]


def test_memory_ownership_dispatches_through_the_usage_validator(monkeypatch):
    class RejectingValidator(NeuronUsage.VALIDATOR):
        @staticmethod
        def validate_attention_memory_ownership(
            memory_roles, active_roles, cluster_roles
        ) -> None:
            assert memory_roles.keys() < active_roles.keys() < cluster_roles.keys()
            raise RuntimeError("replacement validator")

    cluster, _, site, _ = memory_cluster()
    monkeypatch.setattr(NeuronUsage, "VALIDATOR", RejectingValidator)
    state = TransformerEncoderLayerState(torch.randn(2, 5, 8))
    cluster(state)
    with pytest.raises(RuntimeError, match="replacement validator"):
        cluster(state)
    assert site.processed_batches.item() == 1


def test_memory_exception_preserves_keys_outputs_and_upstream_gradients():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(51)
        selective, _, site, memory = memory_cluster()
        torch.manual_seed(51)
        ordinary, _, frozen, _ = memory_cluster(train_attention_source_memory=None)
    assert tuple(dict(selective.named_parameters())) == tuple(
        dict(ordinary.named_parameters())
    )
    site.processed_batches.fill_(1)
    frozen.processed_batches.fill_(1)
    selected_state = selective.state_dict()
    ordinary_state = ordinary.state_dict()
    assert tuple(selected_state) == tuple(ordinary_state)
    for key, tensor in selected_state.items():
        if key != "region_identity":
            torch.testing.assert_close(tensor, ordinary_state[key], atol=0, rtol=0)

    # Compare identical routes on a noncontiguous input with partial padding.
    inputs = torch.randn(2, 8, 5).transpose(1, 2).requires_grad_()
    control = inputs.detach().clone().requires_grad_()
    padding = torch.tensor([[False] * 5, [False] * 3 + [True] * 2])
    output = selective(TransformerEncoderLayerState(inputs, key_padding_mask=padding))
    expected = ordinary(TransformerEncoderLayerState(control, key_padding_mask=padding))
    torch.testing.assert_close(output.hidden, expected.hidden)
    output.hidden[..., 0].sum().backward()
    expected.hidden[..., 0].sum().backward()
    torch.testing.assert_close(inputs.grad, control.grad)
    assert inputs.grad.abs().any() and has_gradient(memory)
    assert all(p.grad is None for p in frozen.parameters())
