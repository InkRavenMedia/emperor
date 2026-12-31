"""Cross-feature acceptance through real growth, learned routing and strict resume."""

from copy import deepcopy
from dataclasses import replace

import pytest
import torch

from emperor.neuron import LocalLearningBatch, NeuronEvolutionStage, NeuronRegionConfig
from emperor.transformer import TransformerEncoderLayerState
from unit.test_neuron_region_encoders import encoder_template, expert_counts
from unit.test_neuron_region_memory_growth import source_memory, visit_twice
from unit.test_neuron_region_students import choose_route, encoder

CHILD = (2, 2, 1)


def growing_grid():
    template = encoder_template(
        experts=2,
        stack_num_layers=1,
        cluster_max_steps=2,
        cluster_halting_flag=False,
        attn_source_memory_flag=True,
        attn_source_memory_chunk_size=2,
        attn_source_memory_grouping_method="AttentionGroupingConfig",
        attn_source_memory_grouping_model_option="LINEAR",
        attn_source_memory_grouping_model_bias_flag=False,
        attn_source_memory_model_option="LINEAR",
    )
    parent = NeuronRegionConfig(
        (1, 2, 1),
        (1, 2, 1),
        template.neuron_config.nucleus_config,
        freeze_after_batches=1,
        train_attention_source_memory=True,
    )
    outer = NeuronRegionConfig(
        (2, 1, 1),
        CHILD,
        encoder(1, 2),
        evolution_stages=(
            NeuronEvolutionStage(
                2,
                encoder(1, 3),
                initialization="mean",
                introduction_batches=2,
                imitation_batches=1,
            ),
            NeuronEvolutionStage(3, encoder(2, 3)),
            NeuronEvolutionStage(4, encoder(2, 4), initialization="copy"),
        ),
    )
    return replace(
        template,
        x_axis_total_neurons=2,
        initial_x_axis_total_neurons=1,
        y_axis_total_neurons=2,
        z_axis_total_neurons=1,
        growth_threshold=2,
        growth_local_maturity_flag=True,
        growth_warmup_steps=4,
        mitosis_initialization_flag=True,
        max_total_growths=1,
        nucleus_regions=(parent, outer),
    )


def ordinary_task(cluster):
    optimizer = torch.optim.AdamW(
        LocalLearningBatch.outer_parameters(cluster), lr=0.001
    )
    return optimizer, torch.optim.lr_scheduler.StepLR(optimizer, 2)


def update(cluster, task, data):
    optimizer, scheduler = task
    output = cluster(data)
    objective = output.hidden[..., 0].sum()
    if output.loss is not None:
        objective = objective + output.loss
    objective.backward()
    optimizer.step()
    scheduler.step()
    optimizer.zero_grad(set_to_none=True)
    return output.hidden.detach()


def promote(cluster, task, data, probe):
    student = cluster.prepare_student(*CHILD)
    assert student is not None
    local = cluster.cluster["neuron_2_2_1"]
    trainer = torch.optim.Adam(student.parameters(), lr=0.002)
    before = [p.detach().clone() for p in student.parameters()]
    local.train_student(data, trainer)
    assert any(
        not torch.equal(p, w) for p, w in zip(student.parameters(), before, strict=True)
    )
    assert torch.isfinite(local.evaluate_student(probe))
    cluster.promote_student(
        *CHILD,
        probe=probe,
        optimizers=(task[0],),
        schedulers=(task[1],),
        student_optimizer=trainer,
    )
    assert local.nucleus is student
    assert not trainer.state and not trainer.param_groups[0]["params"]


@pytest.mark.training
def test_a_and_b_protected_parent_warmup_then_experts_depth_and_next_stage():
    torch.manual_seed(138)
    config = growing_grid()
    model = config.build()
    sender, parent = model.cluster.values()
    data = TransformerEncoderLayerState(torch.randn(2, 5, 8))
    probe = TransformerEncoderLayerState(torch.randn(2, 5, 8))
    visit_twice(model, sender, parent)
    with torch.no_grad():
        model(data)
    assert len(model.cluster) == 2 and int(parent.processed_batches) == 1
    memory = source_memory(parent)
    old = {p: p.detach().clone() for p in parent.parameters()}
    update(model, ordinary_task(model), data)
    changed = {p for p, value in old.items() if not torch.equal(p, value)}
    assert changed <= set(memory.parameters())
    assert changed & set(memory.context.parameters())
    assert changed & set(memory.model.parameters())

    child = model.cluster["neuron_2_2_1"]
    assert child.growth_parent_coordinate.tolist() == [1, 2, 1]
    assert int(child.processed_batches) == int(child.evolution_stage) == 0
    assert all(p.requires_grad for p in child.nucleus.parameters())
    assert all(type(m) is not type(memory) for m in child.nucleus.modules())
    saved_parent = deepcopy(parent.state_dict())
    visit_twice(model, sender, child)
    task = ordinary_task(model)
    raw, references, received = [], [], []

    def observe_child(module, args, result):
        received.append(args[0].hidden.detach().clone())
        raw.append(result.hidden.detach().clone())

    def observe_parent(module, args, result):
        assert not torch.is_grad_enabled()
        references.append(result.hidden.detach().clone())

    with (
        child.register_forward_hook(observe_child),
        parent.nucleus.register_forward_hook(observe_parent),
    ):
        first = update(model, task, data)
        assert model.prepare_student(*CHILD) is None
        last = update(model, task, data)
    assert len(raw) == 4 and len(references) == 3
    # The second visit receives the blended first visit within each batch.
    for index, result in enumerate((received[1], first, received[3], last)):
        weight = (index + 1) / 4
        expected = (
            raw[index]
            if index == 3
            else (raw[index] * weight + references[index] * (1 - weight))
        )
        torch.testing.assert_close(result, expected)
    assert int(child.warmup_remaining_steps) == 0
    assert int(child.processed_batches) == 2
    promote(model, task, data, probe)
    assert expert_counts(child) == {3}
    update(model, task, data)
    promote(model, task, data, probe)
    assert len(child.nucleus.model.layers) == 2
    torch.testing.assert_close(parent.state_dict(), saved_parent, rtol=0, atol=0)
    restored = config.build()
    restored.load_state_dict(deepcopy(model.state_dict()), strict=True)
    resumed = ordinary_task(restored)
    for target, source in zip(resumed, task, strict=True):
        target.load_state_dict(deepcopy(source.state_dict()))
    for cluster, owners in ((model, task), (restored, resumed)):
        torch.manual_seed(63)
        update(cluster, owners, data)
        promote(cluster, owners, data, probe)
        update(cluster, owners, probe)
        evolved = cluster.cluster["neuron_2_2_1"]
        assert int(evolved.evolution_stage) == 3
        assert expert_counts(evolved) == {4}
        assert cluster.prepare_student(*CHILD) is None
        assert int(cluster.cluster["neuron_1_2_1"].processed_batches) == 2
    torch.testing.assert_close(
        model.state_dict(), restored.state_dict(), rtol=0, atol=0
    )
    for target, source in zip(resumed, task, strict=True):
        torch.testing.assert_close(
            target.state_dict(), source.state_dict(), rtol=0, atol=0
        )


@torch.no_grad()
def test_f_two_expansions_masked_beams_reorder_and_resume_mid_introduction():
    torch.manual_seed(63)
    options = dict(
        stack_num_layers=1,
        cluster_halting_flag=False,
        cluster_terminal_top_k=2,
        cluster_x_axis_total_neurons=2,
        cluster_max_steps=2,
        soft_moe_slots_per_expert=2,
        weight_option_flag=True,
        weight_option="MatrixWeightsMixtureConfig",
        weight_mixture_num_experts=3,
    )
    grid = encoder_template(2, **options)
    grid.beam_width = 2
    position = (1, 1, 1)
    grid.nucleus_regions = (
        NeuronRegionConfig(
            position,
            position,
            grid.neuron_config.nucleus_config,
            evolution_stages=tuple(
                NeuronEvolutionStage(
                    threshold,
                    encoder_template(count, **options).neuron_config.nucleus_config,
                    initialization="mean",
                    introduction_batches=3,
                )
                for threshold, count in ((1, 3), (4, 5))
            ),
        ),
    )
    live = grid.build()
    choose_route(live.entry_sampler, 0)
    for site in live.cluster.values():
        choices = site.terminal.neuron_connections.tolist()
        choose_route(site.terminal.sampler, choices.index([1, 1, 1]))
        router = site.terminal.sampler.router.model.layers[0].model
        router.bias_params[choices.index([2, 1, 1])] = 19
    hidden = torch.randn(2, 5, 8)
    pad = torch.tensor([[False] * 4 + [True], [False] * 2 + [True] * 3])
    source = TransformerEncoderLayerState(hidden, key_padding_mask=pad)
    swapped = TransformerEncoderLayerState(hidden.flip(0), key_padding_mask=pad.flip(0))
    live(source)
    for stage, count in enumerate((3, 5), start=1):
        site, other = live.cluster.values()
        assert live.prepare_student(*position) is not None
        live.promote_student(*position, probe=source)
        assert expert_counts(site) == {count} and expert_counts(other) == {2}
        assert int(site.evolution_stage) == stage
        combine = []

        def observe_router(module, args, output, observations=combine):
            observations.append(output.weights[1].detach().clone())

        router = next(
            m for m in site.nucleus.modules() if type(m).__name__ == "SoftMoERouter"
        )
        with router.register_forward_hook(observe_router):
            live(source)
        assert len(combine) > 1
        masses = combine[0].sum(-1)
        assert masses.shape[-1] == count
        assert masses[0, 0].std() > 0 and masses[0, 0, -1] > 0
        assert int(site.introduction_progress) == 1
        restored = grid.build()
        restored.load_state_dict(deepcopy(live.state_dict()), strict=True)
        reference = live.eval()(source).hidden
        replayed = restored.eval()(swapped).hidden.flip(0)
        torch.testing.assert_close(reference[~pad], replayed[~pad])
        for batch in (source, swapped):
            actual = restored.train()(batch).hidden
            expected = live.train()(batch).hidden
            torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(live.state_dict(), restored.state_dict())
        live = restored


def test_rejected_preparation_preserves_checkpoint_and_retry(monkeypatch):
    from unit.test_neuron_expert_introduction import SITE, introduction

    cfg, cluster = introduction(promoted=False)
    cluster.discard_student(*SITE)
    previous = deepcopy(cluster.state_dict())
    rng = torch.get_rng_state()

    def fail(_):
        raise RuntimeError("no processor capacity")

    with monkeypatch.context() as patch:
        patch.setattr(cluster, "reserve_processor_capacity", fail)
        with pytest.raises(RuntimeError, match="no processor capacity"):
            cluster.prepare_student(*SITE)
    assert torch.equal(torch.get_rng_state(), rng)
    torch.testing.assert_close(cluster.state_dict(), previous, rtol=0, atol=0)
    cfg.build().load_state_dict(cluster.state_dict(), strict=True)
    assert cluster.prepare_student(*SITE) is not None


@torch.no_grad()
def test_introduction_reuses_validated_routers_and_rebinds_after_restore(monkeypatch):
    from emperor.experts._expansion import SoftExpertLayout
    from unit.test_neuron_expert_introduction import introduction

    cfg, cluster = introduction(promoted=True)
    initial = deepcopy(cluster.state_dict())
    probe = TransformerEncoderLayerState(hidden=torch.randn(2, 5, 8))
    cluster(probe)
    checkpoint = deepcopy(cluster.state_dict())

    def unexpected(*args):
        raise AssertionError("Re-scanned the entire processor on a steady state step")

    with monkeypatch.context() as patch:
        patch.setattr(SoftExpertLayout, "__init__", unexpected)
        expected = cluster(probe).hidden
    cluster.load_state_dict(initial)
    cluster(probe)
    resumed = cfg.build().train()
    resumed.load_state_dict(checkpoint)
    for model in (cluster, resumed):
        torch.testing.assert_close(model(probe).hidden, expected, rtol=0, atol=0)
        site = model.cluster["neuron_2_1_1"]
        assert all(
            router.expert_contribution is None
            for router in SoftExpertLayout(site.nucleus).routers.values()
        )
