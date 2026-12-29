"""The outer whole-sequence visit owns growth, even with repeated inner transitions."""

from contextlib import ExitStack
from dataclasses import replace

import pytest
import torch

from emperor.layers import (
    AttentionResidualConfig,
    RecurrentLayerConfig,
    TinyRecursiveModelRecurrentConfig,
)
from emperor.transformer.sequence_expansion import ExpansionOwner, SequenceExpansion
from model_runtime.inspection.errors import InspectionError
from model_runtime.inspection.materialization import (
    materialize_configuration,
    materialize_inspection,
)
from model_runtime.inspection.records import InspectionRequest
from model_runtime.inspection.service import validate_configuration
from models.catalog import model_package
from tests.model_packages.test_predictive_bert import batch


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
        continuation_length=3,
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


def nested_model(trm, **settings):
    package = model_package("bert/expert_linear_adaptive")
    request = nested_request(trm, **settings)
    validate_configuration(package, request)
    model = materialize_inspection(package, request).model
    cluster = model.transformer
    assert [m for m in model.modules() if isinstance(m, SequenceExpansion)] == [
        cluster.sequence_expansion
    ]
    assert cluster.sequence_expansion.policy.owner is ExpansionOwner.NEURON
    return model


@pytest.mark.parametrize(
    "trm,compression",
    [(False, "nucleus"), (True, "nucleus"), (True, "transition"), (True, "both")],
)
def test_growth_before_visits_with_recurrent_nuclei(trm, compression):
    settings = {}
    if compression == "transition":
        settings.update(
            cluster_nucleus_compression_flag=False,
            cluster_nucleus_compression_option=None,
        )
    if compression != "nucleus":
        settings.update(
            recurrent_compression_option="SOFT_SLOT", recurrent_compression_slots=6
        )
    model = nested_model(trm, **settings)
    cluster = model.transformer
    visits = []
    transitions = []
    slot_widths = []
    seeds = []

    def observe_growth(module, args, result):
        result.hidden.retain_grad()
        seeds.append(result)

    data = batch()
    with ExitStack() as stack:
        stack.enter_context(
            cluster.sequence_expansion.register_forward_hook(observe_growth)
        )
        for neuron in cluster.cluster.values():
            inner = neuron.nucleus.model
            assert type(inner.cfg) is (
                TinyRecursiveModelRecurrentConfig if trm else RecurrentLayerConfig
            )
            assert inner.step.transitions_per_answer == (3 if trm else 1)
            assert isinstance(inner.cfg.residual_config, AttentionResidualConfig)
            assert neuron.sequence_residual is not None
            assert inner.step.sequence_expansion is None
            assert inner.step.block_model.sequence_expansion is None
            stack.enter_context(
                inner.step.block_model.register_forward_pre_hook(
                    lambda owner, args: slot_widths.append(args[0].hidden.size(1))
                )
            )
            stack.enter_context(
                neuron.register_forward_pre_hook(
                    lambda owner, args: visits.append(
                        (args[0].logical_lengths.tolist(), args[0].spent.tolist())
                    )
                )
            )
            stack.enter_context(
                inner.step.register_forward_hook(
                    lambda owner, args, result: transitions.append(
                        (
                            result.transition_index,
                            result.output_hidden.size(1),
                            torch.is_grad_enabled(),
                        )
                    )
                )
            )
        result = model(data.context)
    assert visits == [([7, 4], [2, 2]), ([7, 4], [2, 2]), ([7, 5], [2, 3])]
    assert result.generated_indices.tolist() == [[5, 6, -1], [2, 3, 4]]
    assert result.original_indices.tolist() == [[0, 1, 2, 3, 4], [0, 1, -1, -1, -1]]
    assert result.state.birth_events.tolist() == [
        [0, 0, 0, 0, 0, 1, 1],
        [0, 0, 1, 1, 3, -1, -1],
    ]
    assert result.state.expansion_events == tuple(
        (ExpansionOwner.NEURON, i, status)
        for i, status in enumerate(("expanded", "skipped", "expanded"), 1)
    )
    assert [r.position_ids.tolist() for r in result.state.sequence_expansions] == [
        [[5, 6], [2, 3]],
        [[-1], [4]],
    ]
    assert [r.prior_counts.tolist() for r in result.state.sequence_expansions] == [
        [0, 0],
        [2, 2],
    ]
    assert result.state.remaining_capacity(
        cluster.sequence_expansion.policy, 2
    ).tolist() == [0, 0]
    steps = 9 if trm else 3
    buckets = [7, 4, 7, 4, 7, 5]
    if compression == "transition":
        assert transitions == [(i, 7, True) for i in range(1, steps + 1)] * 3
        expected = [(n, 6, n) for n in buckets] * steps
    else:
        assert transitions == [(i, 8, True) for i in range(1, steps + 1)] * 6
        expected = [(n, 8, n) for n in buckets]
        if compression == "both":
            expected += [(8, 6, 8)] * (6 * steps)
    assert slot_widths == [8 if compression == "nucleus" else 6] * (6 * steps)
    assert sorted(result.state.compression_lengths) == sorted(expected)
    metrics = result.objective(
        model.word_decoder, data, model.experiment_config, evaluate=False
    )
    (metrics["mlm/loss"] + metrics["continuation/loss"]).backward()
    for parameter in (
        cluster.sequence_expansion.new_position_vector,
        cluster.sequence_expansion.position_scale,
    ):
        assert parameter.grad.isfinite().all() and parameter.grad.norm() > 0
    assert len(seeds) == 2
    for seed in seeds:
        grads = seed.expansion.gather_generated(seed.hidden.grad)[
            seed.expansion.generated_mask
        ]
        assert grads.isfinite().all() and (grads.norm(dim=-1) > 0).all()
    for neuron in cluster.cluster.values():
        modules = [neuron.nucleus.model.step.block_model]
        for compressor in (
            neuron.sequence_compressor,
            neuron.nucleus.model.step.compressor,
        ):
            if compressor is not None:
                modules.append(compressor.scorer)
        for module in modules:
            grads = [p.grad for p in module.parameters() if p.grad is not None]
            assert grads and all(g.isfinite().all() for g in grads)
            assert sum(g.norm() for g in grads) > 0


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


def test_learned_top_k_mixes_two_recurrent_nuclei_with_one_global_budget():
    model = nested_model(
        True,
        cluster_routing_mode="LEARNED",
        cluster_terminal_top_k=2,
        cluster_max_steps=2,
    )
    cluster = model.transformer
    first, second, unused = cluster.cluster.values()
    # Make the real top-k routers repeatedly visit the same two neurons.
    # Otherwise a random out-of-grid winner could end the route after one hop.
    terminal = first.terminal
    with torch.no_grad():
        for sampler, indices in (
            (cluster.entry_sampler, [0, 1]),
            (
                terminal.sampler,
                [terminal.neuron_connections.tolist().index([x, 1, 1]) for x in (1, 2)],
            ),
        ):
            projection = sampler.router.model[0].model
            projection.weight_params.zero_()
            projection.bias_params.zero_()
            projection.bias_params[indices] = torch.tensor([2.0, 1.0])
    data = batch()
    arrivals = []
    with ExitStack() as stack:
        for neuron in cluster.cluster.values():
            stack.enter_context(
                neuron.register_forward_pre_hook(
                    lambda owner, args: arrivals.append(
                        (owner, args[0].logical_lengths.tolist())
                    )
                )
            )
        result = model(data.context)
    assert [lengths for _, lengths in arrivals] == [[7, 4]] * 4 + [[7, 5]] * 2
    assert [owner for owner, _ in arrivals].count(first) == 3
    assert [owner for owner, _ in arrivals].count(second) == 3
    assert result.generated_indices.tolist() == [[5, 6, -1], [2, 3, 4]]
    assert result.state.spent.tolist() == [2, 3]
    assert [r.event for r in result.state.sequence_expansions] == [1, 3]
    assert sorted(result.state.compression_lengths) == sorted(
        [(7, 8, 7)] * 6 + [(4, 8, 4)] * 4 + [(5, 8, 5)] * 2
    )
    losses = result.objective(
        model.word_decoder, data, model.experiment_config, evaluate=False
    )
    losses["continuation/loss"].backward()
    for module in (
        cluster.sequence_expansion,
        first.nucleus.model.step.block_model,
        second.nucleus.model.step.block_model,
        cluster.entry_sampler,
        terminal.sampler,
    ):
        grads = [p.grad for p in module.parameters() if p.grad is not None]
        assert grads and all(g.isfinite().all() for g in grads)
        assert sum(g.norm() for g in grads) > 0
    assert all(p.grad is None for p in unused.nucleus.parameters())


def test_preflight_rejects_truncated_standard_without_reinjection():
    request = nested_request(
        False,
        recurrent_no_gradient_transition_count=1,
        cluster_nucleus_compression_flag=False,
        cluster_nucleus_compression_option=None,
        cluster_attention_residual_flag=False,
    )
    options = {
        k: v
        for k, v in request.overrides.items()
        if not k.startswith("recurrent_residual")
    }
    package = model_package("bert/expert_linear_adaptive")
    with pytest.raises(InspectionError, match="gradient through the recurrent input"):
        validate_configuration(package, replace(request, overrides=options))
    options["recurrent_no_gradient_transition_count"] = 0
    config = materialize_configuration(
        package, replace(request, overrides=options)
    ).configuration
    block = config.experiment_config.encoder_config.neuron_config.nucleus_config.model_config
    block.no_gradient_transition_count = 1
    block.reinject_original_hidden_flag = True
    model = package.build_model(config)
    data = batch()
    result = model(data.context)
    loss = result.objective(
        model.word_decoder, data, model.experiment_config, evaluate=False
    )
    loss["continuation/loss"].backward()
    grad = model.transformer.sequence_expansion.new_position_vector.grad
    assert grad.isfinite().all() and grad.norm() > 0


def test_default_trm_suffix_still_reads_the_outer_seed_in_fast_updates():
    package = model_package("bert/expert_linear_adaptive")
    request = nested_request(
        True,
        cluster_nucleus_compression_flag=False,
        cluster_nucleus_compression_option=None,
        cluster_attention_residual_flag=False,
    )
    options = {
        k: v
        for k, v in request.overrides.items()
        if k != "recurrent_no_gradient_transition_count"
        and not k.startswith("recurrent_residual")
    }
    model = materialize_inspection(package, replace(request, overrides=options)).model
    data = batch()
    result = model(data.context)
    loss = result.objective(
        model.word_decoder, data, model.experiment_config, evaluate=False
    )
    loss["continuation/loss"].backward()
    grad = model.transformer.sequence_expansion.new_position_vector.grad
    assert grad.isfinite().all() and grad.norm() > 0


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
