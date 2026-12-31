"""Recomputation and checkpoint invariants for a partially introduced expert set."""

import pytest
import torch
from torch.utils.checkpoint import checkpoint

from emperor.neuron import NeuronEvolutionStage, NeuronRegionConfig
from emperor.transformer import TransformerEncoderLayerState
from unit.test_neuron_region_encoders import vit_config
from unit.test_neuron_region_students import choose_route, encoder

SITE = (2, 1, 1)


@torch.no_grad()
def introduction(*, promoted):
    config = vit_config(
        experts=2,
        stack_num_layers=1,
        cluster_x_axis_total_neurons=2,
        cluster_max_steps=2,
        cluster_halting_flag=False,
    ).experiment_config.encoder_config
    stage = NeuronEvolutionStage(
        1, encoder(1, 4), initialization="mean", introduction_batches=3
    )
    config.nucleus_regions = (
        NeuronRegionConfig(
            SITE, SITE, config.neuron_config.nucleus_config, evolution_stages=(stage,)
        ),
    )
    cluster = config.build().train()
    first, second = cluster.cluster.values()
    choose_route(cluster.entry_sampler, 0)
    for sender in (first, second):
        destination = sender.terminal.neuron_connections.tolist().index(list(SITE))
        choose_route(sender.terminal.sampler, destination)
    probe = TransformerEncoderLayerState(hidden=torch.randn(2, 5, 8))
    cluster(probe)
    assert int(second.processed_batches) == 1
    assert cluster.prepare_student(*SITE) is not None
    if promoted:
        cluster.promote_student(*SITE, probe=probe)
    return config, cluster


@pytest.mark.parametrize("reentrant", [True, False])
def test_activation_checkpoint_rejects_replay_after_introduction_advances(reentrant):
    _, cluster = introduction(promoted=True)
    site = cluster.cluster["neuron_2_1_1"]
    inputs = torch.randn(2, 5, 8, requires_grad=True)

    def forward(hidden):
        return cluster(TransformerEncoderLayerState(hidden=hidden)).hidden

    output = checkpoint(forward, inputs, use_reentrant=reentrant)
    assert int(site.introduction_progress) == 1
    # Forward used alpha = 1/3. Replaying at 2/3 silently changes gradients.
    with pytest.raises(RuntimeError, match="activation checkpoint"):
        output.square().sum().backward()
    assert int(site.introduction_progress) == 1


@pytest.mark.parametrize("promoted", [False, True])
@pytest.mark.parametrize("corrupted", [1, 3])
def test_restore_requires_exact_prior_expert_count(promoted, corrupted):
    config, cluster = introduction(promoted=promoted)
    state = cluster.state_dict()
    counter = "introduced_experts" if promoted else "student_experts"
    key = f"cluster.neuron_2_1_1.{counter}"
    assert int(state[key]) == 2
    # A positive count below four can still attribute slots to the wrong stage.
    invalid = state | {key: torch.tensor(corrupted)}
    with pytest.raises((ValueError, RuntimeError), match="expert"):
        config.build().load_state_dict(invalid, strict=True)
