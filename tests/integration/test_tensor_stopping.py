import math
from unittest.mock import patch

import pytest
import torch

from emperor.halting import (
    AccelerationConfig,
    AdaptiveComputationTimeConfig,
    ConfidenceStabilityConfig,
    HaltingHiddenStateModeOptions,
    TaskReadout,
)
from emperor.layers import (
    LayerNormPositionOptions,
    NormalizationOptions,
    RecurrentLayerConfig,
)
from emperor.neuron import LocalLearningBatch, NeuronCluster
from emperor.transformer import TransformerEncoderLayerState
from model_packages.test_cluster_local_learning import _prefer_revisit, _small_backbone
from models._cluster_config import _projection
from models._cluster_tensor import TensorClusterStageConfig, _TensorNucleusConfig
from models.catalog import discover_model_packages, model_package
from unit.test_neuron import ScriptedNeuron, ScriptedSampler
from unit.test_neuron_distributed_children import _growing_cluster_config
from unit.test_neuron_visit_routing import SeparateDestinations, sgd, visit_cluster
from unit.test_recurrent_composition_tiny_recursive_model import _RecordingBlockConfig
from unit.test_transformer import linear_stack
from unit.test_transformer_adaptive_grouping import encoder_config

_TENSOR_PACKAGES = [
    package
    for package in discover_model_packages()
    if "FEEDBACK_OPTION" in package.runtime_defaults_spec.supported_keys
    and "CLUSTER_ROUTING_MODE" not in package.runtime_defaults_spec.supported_keys
]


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
    if recurrent is not None:
        cluster_config.neuron_config.nucleus_config.model_config.model_config = (
            recurrent
        )
    if isinstance(policy, AdaptiveComputationTimeConfig):
        cluster_config.halting_config = policy
        cluster_config.beam_width = beam_width
    else:
        cluster_config.stopping_config = policy
    model = package.build_model(config).eval()
    (cluster,) = (m for m in model.modules() if isinstance(m, NeuronCluster))
    (neuron,) = cluster.cluster.values()
    _prefer_revisit(neuron.terminal)
    return model, cluster, neuron


@pytest.mark.parametrize(
    "package", _TENSOR_PACKAGES, ids=[p.catalog_key for p in _TENSOR_PACKAGES]
)
def test_tensor_cluster_probes_real_readout_and_retains_final_gradient(package):
    torch.manual_seed(512)
    model, _, neuron = _classifier(
        package, ConfidenceStabilityConfig(entropy_threshold=10, kl_threshold=100)
    )
    projections = []
    visits = []

    def observe_output(module, inputs, output):
        projections.append(output.hidden)

    def observe_visit(module, inputs, output):
        visits.append(torch.is_grad_enabled())

    neuron.nucleus.register_forward_hook(observe_visit)
    model.output_model.register_forward_hook(observe_output)
    result = model(torch.randn(2, 1, 28, 28))
    logits = result[0] if isinstance(result, tuple) else result
    assert visits == [True, True]
    assert [p.requires_grad for p in projections] == [False, False, True]
    torch.testing.assert_close(projections[1], logits, rtol=0, atol=0)
    logits.sum().backward()
    assert any(p.grad is not None for p in neuron.nucleus.parameters())
    assert any(p.grad is not None for p in model.output_model.parameters())


def _incrementing_cluster(policy, *, beam_width=1):
    _, cluster, _ = _classifier(
        model_package("linears/linear"), policy, beam_width=beam_width
    )
    cluster.entry_sampler = ScriptedSampler(indices=[0], probabilities=[1.0])
    cluster.cluster["neuron_1_1_1"] = ScriptedNeuron(
        routes=[[1, 1, 1]], probabilities=[1.0], delta=[1.0] + [0.0] * 7
    )
    return cluster


def test_tensor_stopped_rows_keep_their_first_answer_across_later_visits():
    policy = ConfidenceStabilityConfig(entropy_threshold=0.2, kl_threshold=0.1)
    cluster = _incrementing_cluster(policy)
    inputs = torch.zeros(2, 8)
    inputs[0, 0] = 10
    calls = []

    def readout(hidden, padding):
        assert padding is None
        calls.append(hidden[:, 0].tolist())
        return hidden[:, :2]

    with TaskReadout.bind(readout), torch.no_grad():
        output, loss, trace = cluster(inputs, return_trace=True)
        reversed_output, _ = cluster(inputs.flip(0))
    assert calls == [[11, 1], [12, 2], [3], [1, 11], [2, 12], [3]]
    assert output[:, 0].tolist() == [12, 3]
    assert loss.item() == 0
    torch.testing.assert_close(reversed_output, output.flip(0))
    assert trace.entry_active_mask.all() and not trace.entry_halt_mask.any()
    assert [s.halt_mask.tolist() for s in trace.steps] == [[True, False], [True, True]]
    assert [s.active_mask.tolist() for s in trace.steps] == [
        [False, True],
        [False, False],
    ]
    assert trace.steps[-1].valid_mask.tolist() == [[False], [True]]
    with pytest.raises(ValueError, match="readout"):
        cluster(inputs)


def test_tensor_training_omits_probes_and_preserves_checkpoint_and_rng():
    package = model_package("linears/linear")
    ordinary, _, _ = _classifier(package, None)
    configured, _, _ = _classifier(package, ConfidenceStabilityConfig())
    configured.load_state_dict(ordinary.state_dict(), strict=True)
    x = torch.randn(2, 1, 28, 28)
    results = []
    for model in (ordinary, configured):
        model.train()
        torch.manual_seed(900)
        logits, loss = model(x)
        (logits.sum() + loss).backward()
        results.append(
            (
                logits.detach(),
                loss.detach(),
                model.state_dict(),
                [p.grad for p in model.parameters()],
                torch.get_rng_state(),
            )
        )
    torch.testing.assert_close(*results, atol=0, rtol=0)


def test_tensor_cap_needs_only_the_final_task_readout():
    model, _, _ = _classifier(
        model_package("linears/linear"),
        ConfidenceStabilityConfig(entropy_threshold=0),
    )
    projections = []

    def observe_output(module, inputs, output):
        projections.append(output.hidden.requires_grad)

    model.output_model.register_forward_hook(observe_output)
    model(torch.ones(2, 1, 28, 28))
    assert projections == [False, False, False, True]


def _readout_child():
    package = model_package("linears/linear")
    settings = dict(
        hidden_dim=4,
        stack_num_layers=1,
        batch_size=2,
        cluster_flag=True,
        cluster_max_steps=3,
    )
    cfg = package.build_configuration(
        config_overrides=package.runtime_defaults_spec.parse_overrides(settings)
    )
    cfg.experiment_config.output_model_config = linear_stack(4, 10, num_layers=2)
    model = package.build_model(cfg).eval()
    cluster = model.main_model.cluster
    _prefer_revisit(next(iter(cluster.cluster.values())).terminal)
    adapter = encoder_config(grouped_feed_forward=False).build().feed_forward_layer
    adapter.model = child = _growing_cluster_config().build()
    model.output_model.layers[0] = adapter
    return model, cluster, child


def _normalized_readout_child(family):
    package = model_package(f"{family}/linear")
    settings = dict(
        hidden_dim=4,
        stack_num_layers=1,
        batch_size=2,
        image_patch_size=14,
        cluster_flag=True,
        cluster_max_steps=3,
        cluster_routing_mode="LEARNED",
    )
    cfg = package.build_configuration(
        config_overrides=package.runtime_defaults_spec.parse_overrides(settings)
    )
    model = package.build_model(cfg).eval()
    (cluster,) = (m for m in model.modules() if isinstance(m, NeuronCluster))
    _prefer_revisit(next(iter(cluster.cluster.values())).terminal)
    stage = TensorClusterStageConfig(
        input_dim=4, output_dim=4, cluster_config=_growing_cluster_config()
    )
    adapter = _TensorNucleusConfig(
        input_dim=4, output_dim=4, model_config=stage
    ).build()
    norm = model.encoder_layer_norm
    norm.module = torch.nn.Sequential(norm.module, adapter)
    return model, cluster, adapter.body.cluster


def _conditional_stopping_child():
    model, outer, readout = _readout_child()
    config = _growing_cluster_config()
    config.growth_threshold = None
    config.stopping_config = ConfidenceStabilityConfig(
        entropy_threshold=10.0, kl_threshold=100.0
    )
    stage = (
        TensorClusterStageConfig(input_dim=4, output_dim=4, cluster_config=config)
        .build()
        .eval()
    )
    next(iter(outer.cluster.values())).nucleus.model.body = stage
    _prefer_revisit(next(iter(stage.cluster.cluster.values())).terminal)
    return model, stage.cluster, readout


@pytest.mark.parametrize(
    "stopping,eval_child", [(True, False), (False, False), (True, True)]
)
@torch.no_grad()
def test_conditional_stopping_checks_the_shared_head_before_routing(
    stopping, eval_child
):
    model, inner, readout = _conditional_stopping_child()
    if not stopping:
        inner.cfg.stopping_config = None
    if eval_child:
        readout.eval()
    visits = []
    with (
        patch("torch.distributed.is_initialized", return_value=True),
        patch("torch.distributed.get_world_size", return_value=2),
        patch("torch.distributed.get_rank", return_value=0),
        patch("torch.distributed.all_reduce") as reduced,
        inner.register_forward_pre_hook(lambda _, args: visits.append(len(args[0]))),
    ):
        for batch in (0, 2):
            images = torch.ones(batch, 1, 28, 28)
            if stopping and not eval_child:
                with pytest.raises(ValueError, match="nested"):
                    model(images)
                assert not visits
            else:
                result = model(images)
                logits = result[0] if isinstance(result, tuple) else result
                assert logits.shape == (batch, 10) and logits.isfinite().all()
        assert reduced.call_count == (0 if stopping else 2)


def test_conditional_stopping_readout_can_share_an_evaluation_child():
    _, inner, readout = _conditional_stopping_child()
    with (
        patch("torch.distributed.is_initialized", return_value=True),
        patch("torch.distributed.get_world_size", return_value=2),
        TaskReadout.bind(inner, modules=(readout,)),
    ):
        with pytest.raises(ValueError, match="nested"):
            TaskReadout.require()
        readout.eval()
        assert TaskReadout.require() is inner


@torch.no_grad()
def test_module_readout_checks_live_children_and_restores_the_outer_binding():
    class Readout(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.projection = _growing_cluster_config().build()

        def forward(self, hidden, padding):
            return self.projection(hidden)[0]

    readout = Readout()
    hidden = torch.randn(2, 4)
    with (
        patch("torch.distributed.is_initialized", return_value=True),
        patch("torch.distributed.get_world_size", return_value=2),
        patch("torch.distributed.all_reduce") as reduced,
        TaskReadout.bind(readout.forward, modules=(None, readout.projection)),
    ):
        with TaskReadout.bind(readout), pytest.raises(ValueError, match="nested"):
            TaskReadout.require()
        with pytest.raises(ValueError, match="nested"):
            TaskReadout.require()
        readout.eval()
        assert TaskReadout.require()(hidden, None).isfinite().all()
        reduced.assert_not_called()
    with pytest.raises(ValueError, match="bound task readout"):
        TaskReadout.require()


@pytest.mark.parametrize("family", ["linears", "vit", "mlp_mixer"])
@pytest.mark.parametrize(
    "stopping,eval_child", [(True, False), (False, False), (True, True)]
)
@torch.no_grad()
def test_stopping_checks_the_readout_before_optional_predictions(
    family, stopping, eval_child
):
    if family == "linears":
        model, cluster, child = _readout_child()
    else:
        model, cluster, child = _normalized_readout_child(family)
    if stopping:
        cluster.cfg.stopping_config = ConfidenceStabilityConfig(
            entropy_threshold=10.0, kl_threshold=100.0
        )
    if eval_child:
        child.eval()
    visits = []
    with (
        patch("torch.distributed.is_initialized", return_value=True),
        patch("torch.distributed.get_world_size", return_value=2),
        patch("torch.distributed.get_rank", return_value=0),
        patch("torch.distributed.all_reduce") as reduced,
        child.register_forward_pre_hook(lambda _, args: visits.append(len(args[0]))),
    ):
        for batch in (0, 2):
            images = torch.randn(batch, 1, 28, 28)
            if stopping and not eval_child:
                with pytest.raises(ValueError, match="nested"):
                    model(images)
            else:
                result = model(images)
                logits = result[0] if isinstance(result, tuple) else result
                assert logits.shape == (batch, 10) and logits.isfinite().all()
        if stopping:
            assert visits == ([0, 2, 2, 2] if eval_child else [])
            reduced.assert_not_called()
        else:
            assert visits == [0, 2]
            assert reduced.call_count == 2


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


def _recurrent_nucleus(*, halting=None, stopping=None):
    return RecurrentLayerConfig(
        input_dim=8,
        output_dim=8,
        recurrent_layer_norm_position=LayerNormPositionOptions.DISABLED,
        recurrent_normalization=NormalizationOptions.LAYER_NORM,
        block_config=_RecordingBlockConfig(input_dim=8, output_dim=8, increment=0.5),
        max_steps=5,
        initial_iterations=5,
        iteration_increment=1,
        forward_calls_before_iteration_increment=1,
        no_gradient_transition_count=0,
        halting_config=halting,
        stopping_config=stopping,
    )


@pytest.mark.parametrize("update", ["BATCH", "PER_VISIT"])
def test_local_mixed_exits_preserve_producers_with_independent_inner_stopping(update):
    _, cluster, neuron = _classifier(
        model_package("linears/linear"),
        ConfidenceStabilityConfig(entropy_threshold=0.2, kl_threshold=0.1),
        recurrent=_recurrent_nucleus(stopping=AccelerationConfig(0.01)),
        update=update,
    )
    cluster.entry_sampler = ScriptedSampler([0], [1.0])
    connection = neuron.terminal.neuron_connections.tolist().index([1, 1, 1])
    neuron.terminal.sampler = ScriptedSampler([connection], [1.0])
    x = torch.zeros(2, 8)
    x[0, 0] = 10

    def readout(hidden, padding):
        assert padding is None
        return torch.stack((hidden[:, 0], torch.zeros_like(hidden[:, 0])), dim=1)

    with TaskReadout.bind(readout), torch.no_grad():
        output, loss, trace = cluster(x, return_trace=True)
    assert trace.exit_rounds.tolist() == [2, 3]
    assert trace.exit_coordinates.tolist() == [[1, 1, 1], [1, 1, 1]]
    assert output[:, 0].tolist() == [12, 3]
    assert loss.item() == 0
    block_inputs = neuron.nucleus.model.body.block_model.inputs
    assert [len(row) for row in block_inputs] == [2] * 6 + [1] * 3
    if update == "PER_VISIT":
        assert neuron.updates.visits == neuron.updates.local_steps == 0
        assert neuron.updates.optimizer is None


@pytest.mark.training
def test_per_visit_training_credits_original_versions_with_inference_stopping():
    cluster = visit_cluster()
    cluster.cfg.stopping_config = ConfidenceStabilityConfig()
    (neuron,) = cluster.cluster.values()
    connections = neuron.terminal.neuron_connections.tolist()
    neuron.terminal.sampler = SeparateDestinations(
        [connections.index([0, 1, 1]), connections.index([1, 1, 1])], [1.0]
    )
    inputs = torch.tensor([1.0, 2.0], dtype=torch.double)[:, None, None].expand(
        -1, 4, 4
    )
    model = neuron.nucleus.model
    w0 = model.weight.item()
    first = inputs * w0**2
    w1 = sgd(w0, inputs)
    w2 = sgd(w1, first[1:])
    with LocalLearningBatch.capture() as recording:
        result, trace = cluster(TransformerEncoderLayerState(inputs), return_trace=True)
        recording.loss()
    assert trace.exit_rounds.tolist() == [1, 2]
    assert neuron.updates.local_steps == 2
    assert model.weight.item() == pytest.approx(w2, abs=1e-14)
    labels = torch.tensor([2.0, -3.0], dtype=torch.double)
    (result.hidden[:, 0, 0] * labels).sum().backward()
    derivative = 2 * (
        w0 * inputs[0, 0, 0] * labels[0] + w1 * first[1, 0, 0] * labels[1]
    )
    torch.testing.assert_close(model.weight.grad, derivative, rtol=0, atol=1e-12)
    assert recording.supervise() == 1
    torch.testing.assert_close(model.weight, w2 - 0.01 * derivative, rtol=0, atol=1e-14)


@pytest.mark.training
def test_per_visit_act_receives_gradients_through_nucleus_answers():
    act = AdaptiveComputationTimeConfig(
        halting_gate_config=_projection(8, 1),
        ponder_cost_weight=0.0,
        min_steps=1,
        threshold=0.99,
        hidden_state_mode=HaltingHiddenStateModeOptions.RAW,
    )
    model, _, neuron = _classifier(
        model_package("linears/linear"),
        ConfidenceStabilityConfig(),
        recurrent=_recurrent_nucleus(halting=act),
        update="PER_VISIT",
    )
    model.train()
    gate = (
        neuron.nucleus.model.body.step.pipeline.halting.model.halting_gate_model.layers[
            0
        ].model
    )
    with torch.no_grad():
        gate.weight_params.zero_()
        gate.bias_params.fill_(-math.log(9))
    with LocalLearningBatch.capture() as recording:
        logits, aux = model(torch.randn(2, 1, 28, 28))
        sender = recording.loss()
    assert neuron.updates.local_steps == 2
    assert gate.bias_params.grad is None
    (logits.sum() + aux + sender).backward()
    assert gate.bias_params.grad.abs().sum() > 0
    assert recording.supervise() == 1
