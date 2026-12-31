from dataclasses import replace

import torch

from emperor.attention import AttentionSourceMemoryConfig
from emperor.neuron import NeuronRegionConfig
from emperor.transformer import TransformerEncoderLayerState
from unit.test_neuron_region_encoders import encoder_template
from unit.test_neuron_region_students import choose_route, has_gradient


def growing_cluster():
    template = encoder_template(
        experts=2,
        stack_num_layers=1,
        cluster_max_steps=2,
        cluster_halting_flag=False,
        attn_source_memory_flag=True,
        attn_source_memory_chunk_size=2,
        attn_source_memory_grouping_method="SumGroupingConfig",
        attn_source_memory_model_option="LINEAR",
    )
    region = NeuronRegionConfig(
        (1, 1, 1),
        (2, 2, 1),
        template.neuron_config.nucleus_config,
        freeze_after_batches=1,
        train_attention_source_memory=True,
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
        nucleus_regions=(region,),
    ).build()


@torch.no_grad()
def visit_twice(cluster, sender, destination):
    choose_route(
        cluster.entry_sampler, cluster.entry_coordinates.tolist().index([1, 1, 1])
    )
    for site in (sender, destination):
        terminal = site.terminal
        route = terminal.neuron_connections.tolist().index(
            [destination.terminal.x_axis_position, 2, 1]
        )
        choose_route(terminal.sampler, route)


def source_memory(site):
    memory_type = AttentionSourceMemoryConfig().registry_owner()
    (memory,) = (m for m in site.nucleus.modules() if isinstance(m, memory_type))
    return memory


def test_protected_parent_warms_up_newborn_without_extra_updates_or_usage():
    cluster = growing_cluster().train()
    sender = cluster.cluster["neuron_1_1_1"]
    parent = cluster.cluster["neuron_1_2_1"]
    memory = source_memory(parent)
    state = TransformerEncoderLayerState(torch.randn(2, 5, 8))
    visit_twice(cluster, sender, parent)
    cluster(state)
    assert len(cluster.cluster) == 2
    assert parent.processed_batches.item() == 1
    assert parent.routed_training_calls.item() == 2

    # The sender matures on this batch. The parent is already memory-only.
    cluster(state).hidden[..., 0].sum().backward()
    assert has_gradient(memory)
    assert {p for p in parent.parameters() if p.grad is not None} <= set(
        memory.parameters()
    )
    assert parent.processed_batches.item() == 2
    assert parent.routed_training_calls.item() == 4
    child = cluster.cluster["neuron_2_2_1"]
    assert child.growth_parent_coordinate.tolist() == [1, 2, 1]
    assert child.processed_batches.item() == child.routed_training_calls.item() == 0
    assert child.warmup_remaining_steps.item() == 4
    child_memory = source_memory(child)
    other = set(child.nucleus.parameters()) - set(child_memory.parameters())
    assert other and all(p.requires_grad for p in other)

    # Enter the child from the sender so the parent runs only as a reference.
    visit_twice(cluster, sender, child)
    references = []
    with memory.register_forward_pre_hook(
        lambda *_: references.append(torch.is_grad_enabled())
    ):
        for batch in (1, 2):
            cluster.zero_grad(set_to_none=True)
            cluster(state).hidden[..., 0].sum().backward()
            assert child.processed_batches.item() == batch
            assert child.routed_training_calls.item() == 2 * batch
            assert child.warmup_remaining_steps.item() == 4 - 2 * batch
            assert has_gradient(child_memory)
            if batch == 1:
                assert any(p.grad is not None and p.grad.abs().any() for p in other)
            else:
                assert all(p.grad is None for p in other)
            assert parent.batch_counter.item() == 0
            assert parent.processed_batches.item() == 2
            assert parent.routed_training_calls.item() == 4
            assert all(p.grad is None for p in parent.parameters())
    # Visits 1–3 blend with the detached parent. Visit 4 is entirely the child.
    assert references == [False, False, False]
