"""Small spatial lifecycle fixtures. No training loop or model selection."""

from copy import deepcopy
from dataclasses import replace
from io import BytesIO

import pytest
import torch

from emperor.neuron import NeuronEvolutionStage, NeuronRegionConfig
from emperor.transformer import TransformerEncoderLayerState
from unit.test_neuron_region_encoders import expert_counts, vit_config
from unit.test_neuron_region_students import choose_route, encoder
from unit.test_neuron_student_usage import usage_config


def tensor_policy(**options):
    config = usage_config(growth_threshold=None)
    region = config.nucleus_regions[0]
    stage = NeuronEvolutionStage(2, region.student_config, **options)
    return replace(
        config,
        nucleus_regions=(
            replace(
                region,
                student_config=None,
                student_after_batches=None,
                evolution_stages=(stage,),
            ),
        ),
    )


def restore(config, original):
    stream = BytesIO()
    torch.save(original.state_dict(), stream)
    stream.seek(0)
    state = torch.load(stream, weights_only=True)
    instance = config.build()
    rng = torch.random.get_rng_state()
    instance.load_state_dict(state, strict=True)
    torch.testing.assert_close(torch.random.get_rng_state(), rng)
    torch.testing.assert_close(instance.state_dict(), state)
    return instance


@pytest.mark.parametrize(
    "bad",
    [
        {"initialization": "invalid"},
        {"after_batches": 0},
        {"after_batches": True},
        {"imitation_batches": 0},
        {"introduction_batches": -1},
        {"introduction_batches": 2},
        {"tolerance": float("nan")},
        {"tolerance": -1},
    ],
)
def test_bad_policy_is_rejected_before_allocation(bad):
    config = tensor_policy()
    region = config.nucleus_regions[0]
    stage = replace(region.evolution_stages[0], **bad)
    region.evolution_stages = (stage,)
    rng = torch.random.get_rng_state()
    with pytest.raises((ValueError, TypeError)):
        config.build()
    torch.testing.assert_close(torch.random.get_rng_state(), rng)


def test_ordered_stages_and_legacy_conflict():
    config = tensor_policy()
    region = config.nucleus_regions[0]
    (stage,) = region.evolution_stages
    region.evolution_stages = (stage, stage)
    with pytest.raises(ValueError, match="increasing"):
        config.build()
    region.evolution_stages = (stage,)
    region.student_config = stage.nucleus_config
    region.student_after_batches = 2
    with pytest.raises(ValueError, match="student_config"):
        config.build()


@pytest.mark.training
def test_prepare_train_evaluate_promote_once_and_continue():
    config = tensor_policy(imitation_batches=1, tolerance=100.0)
    cluster = config.build()
    x = torch.randn(4, 4, requires_grad=True)
    site = cluster.cluster["neuron_1_1_1"]
    assert int(site.evolution_stage) == 0
    with torch.no_grad():
        cluster(x)
        assert cluster.prepare_student(1, 1, 1) is None
        cluster(x)
    assert int(site.processed_batches) == 2
    student = cluster.prepare_student(1, 1, 1)
    assert student is not None
    with pytest.raises(RuntimeError, match="imitation"):
        cluster.promote_student(1, 1, 1, probe=x)
    teacher = deepcopy(site.nucleus.state_dict())
    student_opt = torch.optim.AdamW(student.parameters(), lr=0.01)
    before = site.evaluate_student(x)
    assert not before.requires_grad
    loss = site.train_student(x, student_opt)
    assert not loss.requires_grad
    torch.testing.assert_close(site.nucleus.state_dict(), teacher)
    assert x.grad is None and int(site.processed_batches) == 2
    assert int(site.imitation_steps) == 1
    cluster = restore(config, cluster)
    site = cluster.cluster["neuron_1_1_1"]
    student = site.student
    assert student is not None
    active = site.nucleus
    expected = student(x.detach() + site.coordinate_embedding).detach()
    retired = cluster.promote_student(1, 1, 1, probe=x)
    assert site is cluster.cluster["neuron_1_1_1"] and retired is active
    assert site.student is None and site.nucleus is student
    assert int(site.evolution_stage) == 1
    assert cluster.prepare_student(1, 1, 1) is None
    resumed = restore(config, cluster)
    site = resumed.cluster["neuron_1_1_1"]
    torch.testing.assert_close(
        site.nucleus(x.detach() + site.coordinate_embedding), expected
    )
    assert resumed.prepare_student(1, 1, 1) is None


def test_reject_outstanding_forward_until_backward():
    config = tensor_policy()
    cluster = config.build()
    site = cluster.cluster["neuron_1_1_1"]
    site.processed_batches.fill_(2)
    cluster.prepare_student(1, 1, 1)
    x = torch.randn(2, 4, requires_grad=True)
    loss = cluster(x)[0].square().sum()
    with pytest.raises(RuntimeError, match="backward"):
        cluster.promote_student(1, 1, 1, probe=x)
    loss.backward(retain_graph=True)
    cluster.zero_grad(set_to_none=True)
    with pytest.raises(RuntimeError, match="backward"):
        cluster.promote_student(1, 1, 1, probe=x)
    loss.backward()
    cluster.zero_grad(set_to_none=True)
    cluster.promote_student(1, 1, 1, probe=x)


def test_two_real_stages_expert_then_layer_and_independent_neighbors():
    grid = vit_config(
        experts=2,
        stack_num_layers=1,
        cluster_x_axis_total_neurons=2,
        cluster_max_steps=1,
        cluster_halting_flag=False,
    ).experiment_config.encoder_config
    base = encoder(1, 2)
    grid.nucleus_regions = (
        NeuronRegionConfig(
            (1, 1, 1),
            (2, 1, 1),
            base,
            evolution_stages=(
                NeuronEvolutionStage(
                    1, encoder(1, 4), initialization="mean", introduction_batches=3
                ),
                NeuronEvolutionStage(2, encoder(2, 4)),
            ),
        ),
    )
    cluster = grid.build()
    probe = TransformerEncoderLayerState(torch.randn(2, 5, 8))
    with torch.no_grad():
        choose_route(cluster.entry_sampler, 0)
        first, second = cluster.cluster.values()
        choose_route(
            first.terminal.sampler,
            first.terminal.neuron_connections.tolist().index([1, 1, 1]),
        )
        cluster(probe)
        assert int(second.processed_batches) == 0
        assert cluster.prepare_student(2, 1, 1) is None
        cluster.prepare_student(1, 1, 1)
        assert expert_counts(first) == {2}
        cluster = restore(grid, cluster)
        cluster.promote_student(1, 1, 1, probe=probe)
        first, second = cluster.cluster.values()
        assert expert_counts(first) == {4} and expert_counts(second) == {2}
        assert cluster.prepare_student(1, 1, 1) is None
        cluster(probe)
        resumed = restore(grid, cluster)
        torch.testing.assert_close(
            resumed.eval()(probe).hidden, cluster.eval()(probe).hidden
        )
        student = resumed.prepare_student(1, 1, 1)
        assert student is not None and len(student.model.layers) == 2
        resumed.promote_student(1, 1, 1, probe=probe)
        final = restore(grid, resumed)
        first, second = final.cluster.values()
        assert int(first.evolution_stage) == 2 and len(first.nucleus.model.layers) == 2
        assert int(second.evolution_stage) == 0 and expert_counts(second) == {2}
        assert final.prepare_student(1, 1, 1) is None


def test_direct_cluster_swap_digest_and_cached_optimizer_reconciliation():
    from types import SimpleNamespace

    from emperor.neuron import NeuronClusterOptimizerSyncCallback

    config = replace(usage_config(growth_threshold=None), nucleus_regions=None)
    cluster = config.build()
    proposal = usage_config().nucleus_regions[0].student_config
    x = torch.randn(2, 4)
    trained = proposal.build()
    cluster.replace_nucleus(1, 1, 1, trained, probe=x)
    saved = deepcopy(cluster.state_dict())
    destination = config.build()
    with pytest.raises(RuntimeError, match="register_replacement"):
        destination.load_state_dict(saved)
    destination.register_replacement(proposal)
    sync = NeuronClusterOptimizerSyncCallback()
    optimizer = torch.optim.AdamW(destination.parameters())
    trainer = SimpleNamespace(optimizers=[optimizer])
    sync.sync_optimizers(trainer, destination)
    original = destination.cluster["neuron_1_1_1"]
    previous = original.nucleus
    destination.load_state_dict(saved, strict=True)
    sync.sync_optimizers(trainer, destination)
    assert destination.cluster["neuron_1_1_1"] is original
    assert set(optimizer.param_groups[0]["params"]) == set(destination.parameters())
    assert set(previous.parameters()).isdisjoint(optimizer.param_groups[0]["params"])
    torch.testing.assert_close(cluster.eval()(x), destination.eval()(x))


def test_tolerance_is_checked_on_the_probe_and_wrong_optimizer_cannot_train():
    config = tensor_policy(tolerance=0.0)
    cluster = config.build()
    site = cluster.cluster["neuron_1_1_1"]
    site.processed_batches.fill_(2)
    student = cluster.prepare_student(1, 1, 1)
    with torch.no_grad():
        student.model.bias_params.fill_(99)
    active = site.nucleus
    sample = torch.ones(2, 4)
    with pytest.raises(ValueError, match="student optimizer"):
        site.train_student(sample, torch.optim.AdamW(cluster.parameters()))
    with pytest.raises(ValueError, match="tolerance"):
        cluster.promote_student(1, 1, 1, probe=sample)
    assert site.nucleus is active and site.student is student
    assert int(site.evolution_stage) == int(site.imitation_steps) == 0


def test_prepared_site_does_not_visit_neighbors_for_usage(monkeypatch):
    config = tensor_policy()
    config.initial_x_axis_total_neurons = 2
    cluster = config.build()
    with torch.no_grad():
        from unit.test_neuron import ScriptedSampler
        from unit.test_neuron_student_usage import route_to

        cluster.entry_sampler = ScriptedSampler([0], [1.0])
        first, second = cluster.cluster.values()
        route_to(first, (1, 1, 1))
        visited = []
        original = cluster.usage_region

        def count(site):
            visited.append(site)
            return original(site)

        monkeypatch.setattr(cluster, "usage_region", count)
        cluster(torch.randn(1, 4))
    assert visited == [first] and int(second.processed_batches) == 0


def test_preparation_does_not_change_registration_during_pending_backward():
    cluster = tensor_policy().build()
    site = cluster.cluster["neuron_1_1_1"]
    site.processed_batches.fill_(1)
    pending = cluster(torch.ones(1, 4))[0].sum()
    with pytest.raises(RuntimeError, match="backward"):
        cluster.prepare_student(1, 1, 1)
    assert site.student is None
    pending.backward()
    cluster.zero_grad(set_to_none=True)
    assert cluster.prepare_student(1, 1, 1) is not None


@pytest.mark.training
@pytest.mark.parametrize("data", [torch.zeros(0, 4), torch.full((2, 4), torch.nan)])
def test_bad_student_batch_cannot_earn_credit_or_cause_decay(data):
    cluster = tensor_policy(imitation_batches=1).build()
    site = cluster.cluster["neuron_1_1_1"]
    site.processed_batches.fill_(2)
    student = cluster.prepare_student(1, 1, 1)
    opt = torch.optim.AdamW(student.parameters(), lr=0.1)
    old = deepcopy(student.state_dict())
    with pytest.raises(ValueError, match="valid|finite|empty"):
        site.train_student(data, opt)
    assert int(site.imitation_steps) == 0 and not opt.state
    torch.testing.assert_close(student.state_dict(), old)


def test_progress_registration_failure_rolls_back_model_and_optimizer(monkeypatch):
    cluster = tensor_policy().build()
    site = cluster.cluster["neuron_1_1_1"]
    site.processed_batches.fill_(2)
    opt = torch.optim.AdamW(cluster.parameters())
    active = site.nucleus
    student = cluster.prepare_student(1, 1, 1)
    previous = tuple(opt.param_groups[0]["params"])
    register = site.register_buffer

    def fail(name, *args, **kwargs):
        if name == "active_identity":
            raise RuntimeError("fault during registration")
        return register(name, *args, **kwargs)

    monkeypatch.setattr(site, "register_buffer", fail)
    with pytest.raises(RuntimeError, match="fault"):
        cluster.promote_student(1, 1, 1, probe=torch.ones(2, 4), optimizers=(opt,))
    assert (
        site.nucleus is active
        and site.student is student
        and int(site.evolution_stage) == 0
    )
    assert all(
        p is q for p, q in zip(previous, opt.param_groups[0]["params"], strict=True)
    )
    assert not hasattr(site, "active_identity")


def test_two_adaptive_attention_memories_remain_independently_trainable():
    from emperor.attention import AttentionSourceMemoryConfig
    from emperor.augmentations.adaptive_parameters import MatrixWeightsMixtureConfig

    cfg = vit_config(
        experts=2,
        stack_num_layers=2,
        cluster_max_steps=1,
        cluster_halting_flag=False,
        attn_source_memory_flag=True,
        attn_source_memory_chunk_size=2,
        attn_source_memory_grouping_method="AttentionGroupingConfig",
        attn_source_memory_grouping_model_option="LINEAR",
        attn_source_memory_model_option="ADAPTIVE_LINEAR",
        weight_option_flag=True,
        weight_option="MatrixWeightsMixtureConfig",
        weight_mixture_num_experts=3,
    ).experiment_config.encoder_config
    cfg.nucleus_regions = (
        NeuronRegionConfig(
            (1, 1, 1),
            (1, 1, 1),
            cfg.neuron_config.nucleus_config,
            freeze_after_batches=1,
            train_attention_source_memory=True,
        ),
    )
    cluster = cfg.build()
    site = cluster.cluster["neuron_1_1_1"]
    site.processed_batches.fill_(1)
    inputs = torch.randn(2, 5, 8, requires_grad=True)
    cluster(TransformerEncoderLayerState(inputs)).hidden[..., 0].sum().backward()
    memories = [
        m
        for m in site.nucleus.modules()
        if isinstance(m, AttentionSourceMemoryConfig().registry_owner())
    ]
    assert len(memories) == 2 and inputs.grad.abs().any()
    learned = set()
    for memory in memories:
        assert learned.isdisjoint(memory.parameters())
        learned.update(memory.parameters())
        assert any(
            p.grad is not None and p.grad.abs().any()
            for p in memory.context.parameters()
        )
        banks = [
            m.parameter_bank
            for m in memory.model.modules()
            if isinstance(m, MatrixWeightsMixtureConfig().registry_owner())
        ]
        assert banks and all(p.grad is not None and p.grad.abs().any() for p in banks)
    assert all(p.grad is None for p in set(site.parameters()) - learned)


def test_parameterless_direct_replacement_round_trip():
    from emperor.neuron import NucleusConfig
    from unit.test_neuron import ModeAwareProjectionConfig

    cfg = replace(usage_config(growth_threshold=None), nucleus_regions=None)
    cluster = cfg.build().eval()
    x = torch.randn(3, 4)
    target = NucleusConfig(ModeAwareProjectionConfig(4))
    cluster.replace_nucleus(1, 1, 1, target.build(), probe=x)
    restored = cfg.build().eval()
    restored.register_replacement(target)
    restored.load_state_dict(cluster.state_dict(), strict=True)
    torch.testing.assert_close(cluster(x), restored(x))


def test_nested_tracked_reference_cannot_clear_accumulated_gradients():
    from emperor.neuron import (
        NeuronClusterConfig,
        NeuronSequenceRoutingOptions,
        NucleusConfig,
    )
    from unit.test_neuron import NeuronTestCase
    from unit.test_transformer import encoder_stack

    fixtures = NeuronTestCase()
    template = fixtures.full_sampler_neuron_config(
        model_config=encoder_stack(4, num_layers=1)
    )
    inner = NeuronClusterConfig(
        x_axis_total_neurons=1,
        y_axis_total_neurons=1,
        z_axis_total_neurons=1,
        neuron_config=template,
        max_steps=1,
        sequence_routing_mode=NeuronSequenceRoutingOptions.LEARNED,
        sequence_preserve_positions=True,
        nucleus_regions=(
            NeuronRegionConfig(
                (1, 1, 1), (1, 1, 1), template.nucleus_config, freeze_after_batches=1
            ),
        ),
    )
    site = fixtures.full_sampler_neuron_config(model_config=inner).build()
    site.attach_student(NucleusConfig(encoder_stack(4, num_layers=1)))
    nested = site.nucleus.model.cluster["neuron_1_1_1"]
    nested.processed_batches.fill_(1)
    for parameter in nested.parameters():
        parameter.grad = torch.ones_like(parameter)
    with pytest.raises(RuntimeError, match="nested clusters"):
        site.imitation_loss(TransformerEncoderLayerState(torch.randn(1, 3, 4)))
    assert all(p.grad is not None and p.grad.eq(1).all() for p in nested.parameters())


@pytest.mark.parametrize("previous_sync", [True, False])
@pytest.mark.parametrize("count", [1, 2])
@torch.no_grad()
def test_optimizer_created_before_repeated_checkpoint_reconstruction(
    previous_sync, count
):
    from types import SimpleNamespace

    from emperor.neuron import NeuronClusterOptimizerSyncCallback
    from unit.test_neuron_evolution_regressions import (
        LEFT,
        PROBE,
        choose_site,
        grid_config,
        task_state,
    )

    config = grid_config()
    live = config.build()
    choose_site(live, LEFT)
    destination = config.build()
    optimizer, scheduler = task_state(destination)
    trainer = SimpleNamespace(optimizers=[optimizer])
    sync = NeuronClusterOptimizerSyncCallback()
    if previous_sync:
        sync.sync_optimizers(trainer, destination)
    for _ in range(count):
        live(PROBE)
        live(PROBE)
        live.prepare_student(*LEFT)
        live.promote_student(*LEFT, probe=PROBE)
        destination.load_state_dict(live.state_dict(), strict=True)
    sync.sync_optimizers(trainer, destination)
    (group,) = optimizer.param_groups
    assert group["param_names"] == list(dict(destination.named_parameters()))
    assert [id(p) for p in group["params"]] == [id(p) for p in destination.parameters()]
    assert scheduler.get_last_lr() == [group["lr"]]


def test_shortest_expert_ramp_is_already_complete_on_promotion():
    grid = vit_config(
        experts=2, stack_num_layers=1, cluster_max_steps=1, cluster_halting_flag=False
    ).experiment_config.encoder_config
    grid.nucleus_regions = (
        NeuronRegionConfig(
            (1, 1, 1),
            (1, 1, 1),
            encoder(1, 2),
            evolution_stages=(
                NeuronEvolutionStage(
                    1, encoder(1, 4), initialization="copy", introduction_batches=1
                ),
            ),
        ),
    )
    cluster = grid.build()
    probe = TransformerEncoderLayerState(torch.randn(1, 5, 8))
    with torch.no_grad():
        cluster(probe)
        cluster.prepare_student(1, 1, 1)
        cluster.promote_student(1, 1, 1, probe=probe)
        cluster(probe)
    assert int(cluster.cluster["neuron_1_1_1"].introduction_progress) == 0
    restore(grid, cluster)


@pytest.mark.parametrize("clustered", [True, False])
@pytest.mark.parametrize("training", [True, False])
def test_checkpoint_replay_cannot_silently_run_a_replaced_model(clustered, training):
    from torch.utils.checkpoint import checkpoint

    config = replace(usage_config(growth_threshold=None), nucleus_regions=None)
    model = (config.build() if clustered else config.neuron_config.build()).train(
        training
    )
    source = torch.randn(1, 4, requires_grad=True)
    output = checkpoint(lambda t: model(t)[0], source, use_reentrant=True)
    replacement = usage_config().nucleus_regions[0].student_config.build()
    model.replace_nucleus(*((1, 1, 1) if clustered else ()), replacement, probe=source)
    with pytest.raises(RuntimeError, match="activation checkpoint"):
        output.sum().backward()
    assert all(p.grad is None for p in replacement.parameters())


def test_storage_alias_into_frozen_terminal_is_rejected():
    from unit.test_neuron_region_memory import memory_cluster

    cluster, _, site, memory = memory_cluster()
    site.processed_batches.fill_(1)
    site.terminal.register_parameter(
        "alias", torch.nn.Parameter(memory.model.weight_params.detach())
    )
    with pytest.raises(ValueError, match="shar"):
        cluster(TransformerEncoderLayerState(torch.randn(1, 5, 8)))
    assert int(site.processed_batches) == 1


def test_separate_student_parameter_cannot_share_underlying_teacher_storage():
    cluster = tensor_policy().build()
    site = cluster.cluster["neuron_1_1_1"]
    site.processed_batches.fill_(2)
    student = cluster.prepare_student(1, 1, 1)
    student.model.weight_params = torch.nn.Parameter(site.nucleus.model.weight.detach())
    with pytest.raises(ValueError, match="share"):
        site.imitation_loss(torch.ones(2, 4))


def test_staged_processor_preserves_beam_capacity_and_restore():
    options = dict(
        stack_num_layers=1, cluster_halting_flag=False, cluster_terminal_top_k=2
    )
    grid = vit_config(2, **options).experiment_config.encoder_config
    grid.beam_width = 2
    target = vit_config(
        3, **options
    ).experiment_config.encoder_config.neuron_config.nucleus_config
    grid.nucleus_regions = (
        NeuronRegionConfig(
            (1, 1, 1),
            (1, 1, 1),
            grid.neuron_config.nucleus_config,
            evolution_stages=(NeuronEvolutionStage(1, target),),
        ),
    )
    cluster = grid.build()
    site = cluster.cluster["neuron_1_1_1"]
    site.processed_batches.fill_(1)
    probe = TransformerEncoderLayerState(torch.randn(4, 5, 8))
    with torch.no_grad():
        assert site.nucleus(deepcopy(probe)).hidden.shape == (4, 5, 8)
        cluster.prepare_student(1, 1, 1)
        cluster = restore(grid, cluster)
        cluster.promote_student(1, 1, 1, probe=deepcopy(probe))
        resumed = restore(grid, cluster)
        assert resumed.cluster["neuron_1_1_1"].nucleus(probe).hidden.shape == (4, 5, 8)


def test_backpropagating_an_unrelated_loss_does_not_release_the_hidden_graph():
    from emperor.neuron import NucleusConfig
    from unit.test_neuron import NeuronTestCase
    from unit.test_transformer import encoder_stack

    site = (
        NeuronTestCase()
        .full_sampler_neuron_config(model_config=encoder_stack(4, num_layers=1))
        .build()
    )
    data = TransformerEncoderLayerState(
        torch.randn(2, 5, 4), loss=torch.tensor(1.0, requires_grad=True)
    )
    out = site(data)
    out.loss.backward()
    site.zero_grad(set_to_none=True)
    with pytest.raises(RuntimeError, match="backward"):
        site.replace_nucleus(
            NucleusConfig(encoder_stack(4, num_layers=2)).build(), probe=data
        )
    out.hidden.square().sum().backward()
    assert any(p.grad is not None for p in site.nucleus.parameters())
