import math

import pytest
import torch

from emperor.halting import (
    AdaptiveComputationTimeConfig,
    HaltingHiddenStateModeOptions,
)
from emperor.neuron import NeuronCluster
from model_packages.test_cluster_local_learning import _prefer_revisit, _small_backbone
from models._cluster_config import _projection
from models.catalog import model_package
from unit.test_neuron import ScriptedNeuron, ScriptedSampler


def _classifier(package, policy, *, beam_width=1, recurrent=None, update=None):
    settings = dict(
        _small_backbone(package.identity.model_type),
        batch_size=2,
        cluster_flag=True,
        cluster_max_steps=3,
    )
    if update:
        settings.update(feedback_option="RECONSTRUCTION", update_option=update)
    config = package.build_configuration(
        config_overrides=package.runtime_defaults_spec.parse_overrides(settings)
    )
    cluster_config = config.experiment_config.model_config.cluster_config
    cluster_config.halting_config = policy
    cluster_config.beam_width = beam_width
    model = package.build_model(config).eval()
    (cluster,) = (m for m in model.modules() if isinstance(m, NeuronCluster))
    (neuron,) = cluster.cluster.values()
    _prefer_revisit(neuron.terminal)
    return model, cluster, neuron


def _incrementing_cluster(policy, *, beam_width=1):
    _, cluster, _ = _classifier(
        model_package("linears/linear"), policy, beam_width=beam_width
    )
    cluster.entry_sampler = ScriptedSampler(indices=[0], probabilities=[1.0])
    cluster.cluster["neuron_1_1_1"] = ScriptedNeuron(
        routes=[[1, 1, 1]], probabilities=[1.0], delta=[1.0] + [0.0] * 7
    )
    return cluster


@pytest.mark.parametrize("beam_width", [1, 2])
def test_tensor_act_assigns_remaining_mass_without_scoring_forced_final_route(
    beam_width,
):
    policy = AdaptiveComputationTimeConfig(
        halting_gate_config=_projection(8, 1),
        ponder_cost_weight=0.0,
        min_steps=1,
        threshold=0.99,
        hidden_state_mode=HaltingHiddenStateModeOptions.RAW,
    )
    cluster = _incrementing_cluster(policy, beam_width=beam_width)
    gate = cluster.halting_model.halting_gate_model.layers[0].model
    with torch.no_grad():
        gate.weight_params.zero_()
        gate.bias_params.fill_(-math.log(9))
    calls = []

    def observe_gate(module, inputs, output):
        calls.append(inputs[0].shape[0])

    gate.register_forward_hook(observe_gate)
    output, loss = cluster(torch.zeros(1, 8))
    assert calls == [1, 1, 1]
    assert loss.item() == 0
    assert output[0, 0].item() == pytest.approx(3.4)
    output.sum().backward()
    assert gate.bias_params.grad.item() == pytest.approx(-0.54)
