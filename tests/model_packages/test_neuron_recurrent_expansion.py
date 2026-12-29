"""The outer whole-sequence visit owns growth, even with repeated inner transitions."""

from dataclasses import replace

import pytest
import torch

from emperor.transformer.sequence_expansion import ExpansionOwner
from model_runtime.inspection.errors import InspectionError
from model_runtime.inspection.materialization import (
    materialize_configuration,
)
from model_runtime.inspection.records import InspectionRequest
from model_runtime.inspection.service import validate_configuration
from models.catalog import model_package


@pytest.fixture(autouse=True)
def isolated_random_state():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(235)
        yield


def nested_request(trm, **settings):
    overrides = dict(
        batch_size=2,
        sequence_length=5,
        hierarchical_max_token_bytes=6,
        sequence_expansion_flag=True,
        sequence_expansion_owner="NEURON",
        sequence_expansion_max_new_tokens=2,
        sequence_expansion_fixed_count=2,
        sequence_expansion_budget=3,
        sequence_expansion_max_length=7,
        sequence_expansion_skip=1,
        sequence_expansion_cutoff=3,
        cluster_flag=True,
        cluster_x_axis_total_neurons=3,
        cluster_routing_mode="SEQUENTIAL",
        cluster_nucleus_compression_flag=True,
        cluster_nucleus_compression_option="SOFT_SLOT",
        cluster_nucleus_compression_slots=8,
        cluster_attention_residual_flag=True,
        recurrent_flag=True,
        recurrent_initial_iterations=3,
        recurrent_no_gradient_transition_count=0,
        recurrent_residual_connection_option="AttentionResidualConfig",
        recurrent_residual_block_size=2,
        recurrent_residual_rms_norm_epsilon=1e-6,
    )
    if trm:
        overrides.update(
            recurrent_composition_option="TinyRecursiveModelRecurrentConfig",
            recurrent_answer_update_count=3,
            recurrent_latent_updates_per_answer_update=2,
        )
    else:
        overrides["recurrent_max_steps"] = 3
    overrides.update(settings)
    return InspectionRequest(
        "baseline", overrides, dataset="wiki-text2-bert-hierarchical"
    )


@pytest.mark.parametrize("role", ["TRM", "HRM"])
def test_preflight_rejects_an_answer_only_gradient_path(role):
    package = model_package("bert/expert_linear_adaptive")
    request = nested_request(
        True,
        cluster_nucleus_compression_flag=False,
        cluster_nucleus_compression_option=None,
        cluster_attention_residual_flag=False,
        recurrent_gradient_transition_count=1,
    )
    options = dict(request.overrides)
    del options["recurrent_no_gradient_transition_count"]
    if role == "HRM":
        del options["recurrent_answer_update_count"]
        del options["recurrent_latent_updates_per_answer_update"]
        options.update(
            recurrent_composition_option="HierarchicalReasoningModelRecurrentConfig",
            recurrent_high_cycles=3,
            recurrent_low_cycles=2,
        )
    with pytest.raises(InspectionError, match="fast or low update"):
        validate_configuration(package, replace(request, overrides=options))
    options["recurrent_gradient_transition_count"] = 2
    validate_configuration(package, replace(request, overrides=options))


@pytest.mark.parametrize("owner", ["LAYER", "RECURRENT"])
def test_preflight_rejects_a_lower_owner_in_a_sequence_cluster(owner):
    with pytest.raises(InspectionError, match="NEURON"):
        validate_configuration(
            model_package("bert/expert_linear_adaptive"),
            nested_request(True, sequence_expansion_owner=owner),
        )


def test_reject_mixed_owner_declarations_across_high_and_low_roles():
    from copy import deepcopy

    package = model_package("bert/expert_linear_adaptive")
    request = nested_request(
        False,
        recurrent_composition_option="HierarchicalReasoningModelRecurrentConfig",
        recurrent_high_cycles=3,
        recurrent_low_cycles=2,
    )
    options = dict(request.overrides)
    del options["recurrent_max_steps"]
    cfg = materialize_configuration(
        package, replace(request, overrides=options)
    ).configuration
    cluster = cfg.experiment_config.encoder_config
    loop = cluster.neuron_config.nucleus_config.model_config
    loop.low_block_config = deepcopy(loop.high_block_config)
    loop.low_block_config.layer_config.sequence_expansion_config.policy.owner = (
        ExpansionOwner.RECURRENT
    )
    with pytest.raises(ValueError, match="one shared expansion policy|Conflicting"):
        package.build_model(cfg)
    with pytest.raises(ValueError, match="one shared expansion policy"):
        cluster.build()
