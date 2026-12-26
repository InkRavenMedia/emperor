from copy import deepcopy
from dataclasses import replace
from unittest.mock import patch

import pytest
import torch

from emperor.augmentations.adaptive_parameters import AttentionGroupingConfig
from emperor.compression import CompressionAxisOptions, CompressionConfig
from emperor.datasets.text.bert_pretraining import (
    BertMaskedWordBatch,
    WikiText103BertHierarchical,
)
from emperor.halting import AdaptiveComputationTimeConfig, HaltingHiddenStateModeOptions
from emperor.layers import RecurrentCompressionConfig
from emperor.neuron import (
    NeuronClusterConfig,
    NeuronHaltingOwnerOptions,
    NeuronSequenceRoutingOptions,
    TerminalRoutingTreeConfig,
    TerminalRoutingTreeDepthOptions,
)
from emperor.transformer import TransformerEncoderLayerState
from models._cluster_tensor import TensorClusterStageConfig
from models.catalog import model_package
from support.layers import weighted_memory_config
from support.recurrent import inner_thinking_config
from unit.test_attention_model_mixer import _mixer_config, _mixture_mixing_config
from unit.test_attention_source_memory import source_memory_config
from unit.test_byte_contextual_embedding import contextual_config
from unit.test_experts_interface import _shared_model
from unit.test_halting import gate_config, soft_config, stick_config
from unit.test_hierarchical_transformer_contracts import batch_for, reference
from unit.test_layer_stack_builder import make_gate_config
from unit.test_neuron import NeuronTestCase
from unit.test_neuron_distributed_forward_contract import _sequential_parent
from unit.test_neuron_local_routing import _local_tensor_config
from unit.test_neuron_routing_integrity import _act
from unit.test_transformer import encoder_stack, linear_stack
from unit.test_transformer_adaptive_grouping import encoder_config

_SELECTED_ROWS = {
    "attention memory": 3,
    "attention scorer": 5,
    "chunked scorer": 8,
    "chunked bias": 4,
    "sparse expert": 6,
    "shared ACT": 5,
    "per-layer ACT": 5,
}


def _attention_memory(path):
    memory = source_memory_config(chunk_size=2)
    if path == "attention scorer":
        scorer = linear_stack(4, 1, num_layers=2)
        scorer.layer_config.gate_config = make_gate_config(4)
        memory.grouping_config = AttentionGroupingConfig(
            chunk_size=2, model_config=scorer
        )
    return memory


def _growing_cluster_config():
    return NeuronClusterConfig(
        x_axis_total_neurons=1,
        y_axis_total_neurons=1,
        z_axis_total_neurons=1,
        max_steps=1,
        growth_threshold=99,
        neuron_config=NeuronTestCase().full_sampler_neuron_config(),
    )


def _conditional_gate(kind, minimum):
    config = (soft_config if kind == "soft" else stick_config)(4, min_steps=minimum)
    config.halting_gate_config = gate_config(4, num_layers=2)
    model = config.build().eval()
    gate = model._gate if kind == "soft" else model.halting_gate_model
    layer = encoder_config(grouped_feed_forward=False).build().feed_forward_layer
    layer.model = child = _growing_cluster_config().build()
    gate.layers[0] = layer
    return model, child


@pytest.mark.parametrize("kind,minimum", [("soft", 1), ("soft", 3), ("stick", 3)])
def test_standalone_gate_checks_dynamic_children_before_skipping_rows(kind, minimum):
    gate, child = _conditional_gate(kind, minimum)
    with (
        patch("torch.distributed.is_initialized", return_value=True),
        patch("torch.distributed.get_world_size", return_value=2),
        patch("torch.distributed.get_rank", return_value=0),
        patch("torch.distributed.all_reduce") as reduced,
    ):
        for counts in ([], [0, 0], [0, 1]):
            hidden = torch.randn(len(counts), 4)
            state, _ = gate.update_halting_state(None, hidden)
            state.step_count = torch.tensor(counts, dtype=torch.long)
            with pytest.raises(ValueError, match="nested"):
                gate.update_halting_state(state, hidden)
            child.eval()
            _, answer = gate.update_halting_state(state, hidden)
            assert answer.shape == hidden.shape and answer.isfinite().all()
            child.train()
        reduced.assert_not_called()


@pytest.mark.parametrize("minimum", [1, 3])
def test_stick_breaking_allows_dynamic_children_on_synchronized_steps(minimum):
    gate, _ = _conditional_gate("stick", minimum)
    with (
        patch("torch.distributed.is_initialized", return_value=True),
        patch("torch.distributed.get_world_size", return_value=2),
        patch("torch.distributed.get_rank", return_value=0),
        patch("torch.distributed.all_reduce") as reduced,
    ):
        for batch in (0, 2):
            reduced.reset_mock()
            hidden = torch.randn(batch, 4)
            state = None
            for _ in range(4):
                state, answer = gate.update_halting_state(state, hidden)
                assert answer.shape == hidden.shape and answer.isfinite().all()
            assert reduced.call_count == 5 - minimum


def test_cluster_checks_its_shared_halting_gate_before_sampling_even_on_empty_ranks():
    policy = replace(stick_config(), halting_gate_config=gate_config(num_layers=2))
    config = replace(
        _growing_cluster_config(), growth_threshold=None, halting_config=policy
    )
    parent = config.build().eval()
    layer = encoder_config(grouped_feed_forward=False).build().feed_forward_layer
    layer.model = child = _growing_cluster_config().build()
    parent.halting_model.halting_gate_model.layers[0] = layer
    sampler = parent.entry_sampler
    with (
        patch("torch.distributed.is_initialized", return_value=True),
        patch("torch.distributed.get_world_size", return_value=2),
        patch("torch.distributed.all_reduce") as reduced,
        patch.object(
            sampler,
            "sample_probabilities_and_indices",
            wraps=sampler.sample_probabilities_and_indices,
        ) as sampled,
        patch.object(child, "forward", wraps=child.forward) as visited,
    ):
        for batch in (0, 2):
            with pytest.raises(ValueError, match="nested"):
                parent(torch.ones(batch, 4))
        sampled.assert_not_called()
        visited.assert_not_called()
        child.eval()
        empty, _ = parent(torch.ones(0, 4))
        assert empty.shape == (0, 4)
        visited.assert_not_called()
        hidden, loss = parent(torch.ones(2, 4))
        assert hidden.isfinite().all() and loss.isfinite()
        sampled.assert_called()
        visited.assert_called()
        reduced.assert_not_called()


def _encoder_config(path):
    if path in ("shared ACT", "per-layer ACT"):
        stack = encoder_stack(embedding_dim=4, num_layers=2)
        policy = AdaptiveComputationTimeConfig(
            threshold=0.99,
            min_steps=1,
            ponder_cost_weight=0.0,
            hidden_state_mode=HaltingHiddenStateModeOptions.RAW,
            halting_gate_config=linear_stack(4, 1, num_layers=2),
        )
        if path == "shared ACT":
            stack.shared_halting_config = policy
        else:
            stack.layer_config.halting_config = policy
        return stack

    stack = encoder_stack(embedding_dim=4, num_layers=1)
    encoder = stack.layer_config.layer_model_config
    if path == "sparse expert":
        encoder.feed_forward_config.stack_config = _shared_model().cfg
    else:
        encoder.attention_config.source_memory_flag = True
        encoder.attention_config.source_memory_config = _attention_memory(path)
    return stack


def _adaptive_child(path):
    config = encoder_config()
    stack = config.feed_forward_config.stack_config
    augmentation = stack.layer_config.layer_model_config.adaptive_augmentation_config
    grouping = augmentation.grouping_config
    if path == "chunked scorer":
        scorer = linear_stack(4, 1, num_layers=2)
        scorer.layer_config.gate_config = make_gate_config(4)
        augmentation.grouping_config = AttentionGroupingConfig(
            scope=grouping.scope,
            sequence_length=grouping.sequence_length,
            input_order=grouping.input_order,
            chunk_size=2,
            model_config=scorer,
        )
    elif path == "chunked bias":
        augmentation.grouping_config = replace(grouping, group_count=None, chunk_size=2)

    parent = _sequential_parent()
    site = next(iter(parent.cluster.values()))
    layer = config.build().feed_forward_layer
    site.nucleus.model = layer
    adapter = encoder_config(grouped_feed_forward=False).build().feed_forward_layer
    adapter.model = child = _growing_cluster_config().build()
    adaptive = layer.model.model.layers[0].model.adaptive_behaviour
    if path == "chunked scorer":
        gate = adaptive.grouper.scorer.layers[0].pipeline.postprocessing.gate
        gate.model.layers[0] = adapter
    else:
        adaptive.bias_model.model = adapter
    return parent, site, child


def _conditional_child(path):
    if path.startswith("chunked"):
        return _adaptive_child(path)
    cfg = _growing_cluster_config()
    child = cfg.build()
    stack = _encoder_config(path)
    parent = replace(
        cfg,
        sequence_routing_mode=NeuronSequenceRoutingOptions.SEQUENTIAL,
        growth_threshold=None,
        neuron_config=NeuronTestCase().full_sampler_neuron_config(model_config=stack),
    ).build()
    site = next(iter(parent.cluster.values()))
    first = site.nucleus.model.layers[0]
    layer = first.model
    # The built-in feed-forward layer accepts the cluster's tensor and loss pair.
    adapter = deepcopy(layer.feed_forward_layer)
    adapter.model = child
    if path in ("shared ACT", "per-layer ACT"):
        first.pipeline.halting.model.halting_gate_model.layers[0] = adapter
    elif path == "attention memory":
        layer.self_attention_model.projector.source_memory.model = adapter
    elif path == "attention scorer":
        memory = layer.self_attention_model.projector.source_memory
        scorer = memory.context.grouper.scorer
        scorer.layers[0].pipeline.postprocessing.gate.model.layers[0] = adapter
    else:
        mixture = layer.feed_forward_model.model
        mixture.expert_stack.layers[0].model.expert_modules[0] = adapter
        # Preserve the input through the attention residual. The first feature
        # then determines whether expert zero is in the top two.
        with torch.no_grad():
            for parameter in layer.self_attention_model.parameters():
                parameter.zero_()
            weights = mixture.shared_sampler.router.model.layers[0].model.weight_params
            weights.zero_()
            weights[0] = torch.tensor([4.0, 1.0, -5.0])
    return parent, site, child


def _padded_sequence(lengths):
    hidden = torch.tensor([2.0, 1.0, 0.0, 0.0]).repeat(2, 3, 1)
    padding = torch.arange(3) >= torch.tensor(lengths)[:, None]
    return TransformerEncoderLayerState(hidden, key_padding_mask=padding)


def _state(path, selected):
    if path.startswith("chunked"):
        return TransformerEncoderLayerState(torch.randn(2 if selected else 0, 4, 4))
    if path != "sparse expert":
        return _padded_sequence([2, 3] if selected else [0, 0])
    hidden = torch.tensor([2.0, 1.0, 0.0, 0.0]).repeat(2, 3, 1)
    if not selected:
        hidden[..., 0] = -2.0
    return TransformerEncoderLayerState(hidden)


@pytest.mark.parametrize("path", _SELECTED_ROWS)
def test_conditional_encoder_child_rejected_even_on_the_rank_that_skips_it(path):
    parent, site, child = _conditional_child(path)
    visits = []
    with (
        patch("torch.distributed.is_initialized", return_value=True),
        patch("torch.distributed.get_world_size", return_value=2),
        patch("torch.distributed.get_rank", return_value=0),
        patch("torch.distributed.all_reduce") as reduced,
        child.register_forward_pre_hook(lambda _, args: visits.append(len(args[0]))),
    ):
        for owner in (parent, site, site.nucleus.model):
            for selected in (True, False):
                with pytest.raises(ValueError, match="nested"):
                    owner(_state(path, selected))
        assert visits == []
        reduced.assert_not_called()


@pytest.mark.parametrize("path", _SELECTED_ROWS)
@pytest.mark.parametrize("mode", ["fixed", "eval", "single rank"])
def test_safe_conditional_encoder_child_runs_only_when_selected(path, mode):
    parent, _, child = _conditional_child(path)
    visits = []
    if mode == "fixed":
        child.growth_threshold = None
    elif mode == "eval":
        child.eval()
    ranks = 1 if mode == "single rank" else 2
    with (
        patch("torch.distributed.is_initialized", return_value=True),
        patch("torch.distributed.get_world_size", return_value=ranks),
        patch("torch.distributed.get_rank", return_value=0),
        patch("torch.distributed.all_reduce") as reduced,
        child.register_forward_pre_hook(lambda _, args: visits.append(len(args[0]))),
    ):
        assert parent(_state(path, False)).hidden.isfinite().all()
        assert visits == []
        assert parent(_state(path, True)).hidden.isfinite().all()
        assert visits == [_SELECTED_ROWS[path]]
        if ranks > 1:
            reduced.assert_not_called()


def test_fixed_group_count_allows_unconditional_adaptive_generator():
    parent, _, child = _adaptive_child("fixed bias")
    visits = []
    with (
        patch("torch.distributed.is_initialized", return_value=True),
        patch("torch.distributed.get_world_size", return_value=2),
        patch("torch.distributed.get_rank", return_value=0),
        patch("torch.distributed.all_reduce") as reduced,
        child.register_forward_pre_hook(lambda _, args: visits.append(len(args[0]))),
    ):
        output = parent(TransformerEncoderLayerState(torch.randn(2, 4, 4)))
        assert output.hidden.isfinite().all()
        assert visits == [4]
        reduced.assert_called_once()


def _tree_child(*, at_root=False):
    config = NeuronTestCase().neuron_config()
    config.terminal_config.routing_tree_config = TerminalRoutingTreeConfig(
        depth=TerminalRoutingTreeDepthOptions.TWO,
        direction_branch_counts=(4,),
        direction_top_k=(1,),
    )
    neuron = config.build()
    root = neuron.terminal.sampler.root
    with torch.no_grad():
        direction = root.sampler.router.model.layers[0].model
        direction.weight_params.zero_()
        direction.weight_params[0] = torch.tensor([5.0, -5.0, 0.0, 0.0])
        direction.bias_params.zero_()
    router = (root if at_root else root.branches[0]).sampler.router
    adapter = encoder_config(grouped_feed_forward=False).build().feed_forward_layer
    adapter.model = child = _growing_cluster_config().build()
    router.model = linear_stack(4, router.router_output_dim, num_layers=2).build()
    router.model.layers[0] = adapter
    return neuron, child


def test_standalone_tree_checks_all_conditional_branches_before_routing():
    neuron, child = _tree_child()
    visits = []
    with (
        patch("torch.distributed.is_initialized", return_value=True),
        patch("torch.distributed.get_world_size", return_value=2),
        patch("torch.distributed.get_rank", return_value=0),
        patch("torch.distributed.all_reduce") as reduced,
        child.register_forward_pre_hook(lambda _, args: visits.append(len(args[0]))),
    ):
        for owner in (neuron.terminal, neuron.route_signal, neuron):
            for sign in (-1.0, 1.0):
                with pytest.raises(ValueError, match="nested"):
                    owner(torch.full((2, 4), sign))
        assert visits == []
        child.eval()
        neuron.terminal(-torch.ones(2, 4))
        assert visits == []
        neuron.terminal(torch.ones(2, 4))
        assert visits == [2]
        reduced.assert_not_called()


def test_standalone_tree_allows_synchronized_root_sampler():
    neuron, _ = _tree_child(at_root=True)
    with (
        patch("torch.distributed.is_initialized", return_value=True),
        patch("torch.distributed.get_world_size", return_value=2),
        patch("torch.distributed.get_rank", return_value=0),
        patch("torch.distributed.all_reduce") as reduced,
    ):
        for sign in (-1.0, 1.0):
            outputs = neuron.terminal(torch.full((2, 4), sign))
            assert all(value.isfinite().all() for value in outputs)
        assert reduced.call_count == 2


def test_compressed_layer_allows_a_synchronized_gate_after_restoration():
    stack = encoder_stack(embedding_dim=4, num_layers=1)
    stack.layer_config.compression_config = RecurrentCompressionConfig(max_slots=2)
    stack.layer_config.gate_config = make_gate_config(4)
    encoder = stack.build()
    layer = encoder.layers[0]
    adapter = deepcopy(layer.model.feed_forward_layer)
    child = _growing_cluster_config().build()
    adapter.model = child
    layer.pipeline.postprocessing.gate.model.layers[0] = adapter
    visits = []
    with (
        patch("torch.distributed.is_initialized", return_value=True),
        patch("torch.distributed.get_world_size", return_value=2),
        patch("torch.distributed.get_rank", return_value=0),
        patch("torch.distributed.all_reduce") as reduced,
        child.register_forward_pre_hook(lambda _, args: visits.append(args[0].shape)),
    ):
        for lengths in ([2, 3], [0, 0]):
            output = encoder(_padded_sequence(lengths))
            assert output.hidden.isfinite().all()
        assert visits == [(2, 3, 4), (2, 3, 4)]
        assert reduced.call_count == 2


def _mixer_expert_child(*, compressed=True):
    mixture = _mixture_mixing_config(configured_dim=4)
    mixture.stack_config.num_layers = 2
    layer = mixture.stack_config.layer_config
    layer.gate_config = make_gate_config(4)
    if compressed:
        layer.compression_config = CompressionConfig(
            axis=CompressionAxisOptions.FEATURE, max_slots=3
        )
    stack = encoder_stack(embedding_dim=4, num_layers=1)
    stack.layer_config.layer_model_config.attention_config = _mixer_config(
        sequence_length=4, mixing_model_config=mixture
    )
    parent = _sequential_parent()
    site = next(iter(parent.cluster.values()))
    site.nucleus.model = stack.build()
    encoder = site.nucleus.model.layers[0].model
    model = encoder.self_attention_model.processor.mixing_model
    adapter = deepcopy(encoder.feed_forward_layer)
    adapter.model = child = _growing_cluster_config().build()
    model.expert_stack.layers[0].pipeline.postprocessing.gate.model.layers[0] = adapter
    return parent, child


def _byte_child(name):
    config = contextual_config(hidden_dim=4, top_k=3)
    config.byte_moe_config.sampler_config.coefficient_of_variation_loss_weight = 0.0
    config.context_moe_config.sampler_config.coefficient_of_variation_loss_weight = 0.0
    embedding = config.build()
    stage = TensorClusterStageConfig(
        input_dim=4, output_dim=4, cluster_config=_growing_cluster_config()
    ).build()
    getattr(embedding, name).expert_modules[0].layers[1] = stage
    return embedding, stage.cluster


@pytest.mark.parametrize("name", ["byte_moe", "context_moe"])
def test_contextual_embedding_skips_experts_on_fully_masked_batches(name):
    embedding, child = _byte_child(name)
    visits = []
    with (
        patch("torch.distributed.is_initialized", return_value=True),
        patch("torch.distributed.get_world_size", return_value=2),
        patch("torch.distributed.get_rank", return_value=0),
        patch("torch.distributed.all_reduce") as reduced,
        child.register_forward_pre_hook(lambda _, args: visits.append(len(args[0]))),
    ):
        for selected in (False, True):
            mask = torch.full((1, 2), selected)
            with pytest.raises(ValueError, match="nested"):
                embedding([["a", "b"]], mask)
        assert visits == []
        child.eval()
        for selected in (False, True):
            result = embedding([["a", "b"]], torch.full((1, 2), selected))
            assert result.hidden.isfinite().all()
            assert visits == ([2] if selected else [])
        reduced.assert_not_called()


def _per_sample_memory_child(target):
    config = weighted_memory_config(4)
    if target != "unconditional":
        config.test_time_training_learning_rate = 0.1
        config.test_time_training_num_inner_steps = 1
    memory = config.build()
    adapter = encoder_config(grouped_feed_forward=False).build().feed_forward_layer
    adapter.model = child = _growing_cluster_config().build()
    owner = memory.memory_decoder if target == "decoder" else memory.memory_model
    owner.layers[0] = adapter
    return memory, child


def _thinking_child(target):
    config = inner_thinking_config(
        input_dim=4,
        output_dim=4,
        max_steps=2,
        initial_iterations=2,
        selection_ratio=0.5,
        compression_config=RecurrentCompressionConfig(max_slots=2),
        gate_config=make_gate_config(4),
        block_config=encoder_stack(embedding_dim=4, num_layers=1),
    )
    config.sampler_config.router_config.model_config = linear_stack(4, 1, num_layers=2)
    thinking = config.build()
    adapter = encoder_config(grouped_feed_forward=False).build().feed_forward_layer
    adapter.model = child = _growing_cluster_config().build()
    if target == "gate":
        thinking.step.pipeline.postprocessing.gate.model.layers[0] = adapter
    else:
        thinking.samplers[0].router.model.layers[0] = adapter
    parent = _sequential_parent()
    site = next(iter(parent.cluster.values()))
    site.nucleus.model = thinking
    return parent, child


@pytest.mark.parametrize("target", ["sampler", "gate"])
def test_inner_thinking_checks_prefix_sampling_but_allows_the_outer_gate(target):
    parent, _ = _thinking_child(target)
    with (
        patch("torch.distributed.is_initialized", return_value=True),
        patch("torch.distributed.get_world_size", return_value=2),
        patch("torch.distributed.get_rank", return_value=0),
        patch("torch.distributed.all_reduce") as reduced,
    ):
        for lengths in ([3, 3], [0, 0]):
            for causal in (True, False):
                state = _padded_sequence(lengths)
                if causal:
                    state.attention_mask = torch.ones(3, 3, dtype=torch.bool).triu(1)
                if target == "sampler":
                    with pytest.raises(ValueError, match="nested"):
                        parent(state)
                    reduced.assert_not_called()
                else:
                    assert parent(state).hidden.isfinite().all()
                    assert reduced.call_count == 2
                    reduced.reset_mock()


@pytest.mark.parametrize("target", ["model", "decoder", "unconditional"])
def test_memory_checks_models_that_adapt_to_each_sample(target):
    memory, child = _per_sample_memory_child(target)
    visits = []
    with (
        patch("torch.distributed.is_initialized", return_value=True),
        patch("torch.distributed.get_world_size", return_value=2),
        patch("torch.distributed.get_rank", return_value=0),
        patch("torch.distributed.all_reduce") as reduced,
        child.register_forward_pre_hook(lambda _, args: visits.append(len(args[0]))),
    ):
        for batch in (0, 3):
            values = torch.randn(batch, 4)
            if target == "unconditional":
                assert memory(values).isfinite().all()
            else:
                with pytest.raises(ValueError, match="nested"):
                    memory(values)
        assert visits == ([0, 3] if target == "unconditional" else [])
        assert reduced.call_count == len(visits)


@pytest.mark.parametrize("compressed", [True, False])
def test_mixer_checks_expert_gates_only_when_the_stack_runs_per_image(compressed):
    parent, child = _mixer_expert_child(compressed=compressed)
    visits = []
    with (
        patch("torch.distributed.is_initialized", return_value=True),
        patch("torch.distributed.get_world_size", return_value=2),
        patch("torch.distributed.get_rank", return_value=0),
        patch("torch.distributed.all_reduce") as reduced,
        child.register_forward_pre_hook(lambda _, args: visits.append(len(args[0]))),
    ):
        for batch in (1, 3):
            state = TransformerEncoderLayerState(torch.randn(batch, 4, 4))
            if compressed:
                with pytest.raises(ValueError, match="nested"):
                    parent(state)
            else:
                assert parent(state).hidden.isfinite().all()
        assert visits == ([] if compressed else [4, 12])
        assert reduced.call_count == len(visits)


def _entry_child(path):
    if path == "local":
        parent = _local_tensor_config().build().eval()
    else:
        cfg = replace(
            _growing_cluster_config(),
            x_axis_total_neurons=2,
            growth_threshold=None,
            beam_width=2 if path.endswith("beams") else 1,
        )
        if not path.startswith("tensor"):
            cfg.sequence_routing_mode = NeuronSequenceRoutingOptions.LEARNED
            cfg.neuron_config = NeuronTestCase().full_sampler_neuron_config(
                model_config=encoder_stack(embedding_dim=4, num_layers=1)
            )
        if path == "winner ACT":
            cfg.halting_owner = NeuronHaltingOwnerOptions.WINNING_NEURON
            cfg.halting_config = _act(HaltingHiddenStateModeOptions.RAW, minimum=1)
        parent = cfg.build()
    router = parent.entry_sampler.router
    adapter = encoder_config(grouped_feed_forward=False).build().feed_forward_layer
    adapter.model = child = _growing_cluster_config().build()
    router.model = linear_stack(4, router.router_output_dim, num_layers=2).build()
    router.model.layers[0] = adapter
    return parent, child


def _entry_input(path, batch):
    if path.startswith("tensor") or path == "local":
        return torch.randn(batch, 4)
    return TransformerEncoderLayerState(torch.randn(batch, 3, 4))


@pytest.mark.parametrize("path", ["tensor", "tensor beams", "encoder"])
def test_unconditional_entry_child_reduces_once_even_on_empty_batches(path):
    parent, _ = _entry_child(path)
    with (
        patch("torch.distributed.is_initialized", return_value=True),
        patch("torch.distributed.get_world_size", return_value=2),
        patch("torch.distributed.get_rank", return_value=0),
        patch("torch.distributed.all_reduce") as reduced,
    ):
        for batch in (0, 2):
            output = parent(_entry_input(path, batch))
            hidden = output[0] if isinstance(output, tuple) else output.hidden
            assert hidden.isfinite().all()
            reduced.assert_called_once()
            reduced.reset_mock()


@pytest.mark.parametrize("path", ["encoder beams", "winner ACT", "local", "alias"])
def test_entry_child_rejected_when_entry_can_skip_or_a_site_shares_it(path):
    parent, child = _entry_child(path)
    if path == "alias":
        site = next(iter(parent.cluster.values()))
        site.nucleus.model.layers[0].model.feed_forward_layer.model = child
    visits = []
    with (
        patch("torch.distributed.is_initialized", return_value=True),
        patch("torch.distributed.get_world_size", return_value=2),
        patch("torch.distributed.get_rank", return_value=0),
        patch("torch.distributed.all_reduce") as reduced,
        child.register_forward_pre_hook(lambda _, args: visits.append(len(args[0]))),
    ):
        for batch in (0, 2):
            with pytest.raises(ValueError, match="nested"):
                parent(_entry_input(path, batch))
        assert visits == []
        reduced.assert_not_called()


def _hierarchical_child(path):
    config = reference(byte_dim=4, backbone_dim=4, batch_size=2)
    backbone = replace(
        _growing_cluster_config(),
        growth_threshold=None,
        sequence_routing_mode=NeuronSequenceRoutingOptions.SEQUENTIAL,
        neuron_config=NeuronTestCase().full_sampler_neuron_config(
            model_config=config.backbone_config
        ),
    )
    model = replace(config, backbone_config=backbone).build()
    site = next(iter(model.backbone.cluster.values()))
    stack = {
        "backbone": site.nucleus.model,
        "encoder": model.encoder.encoder.encoder_model,
        "decoder": model.decoder.decoder.decoder_model,
    }[path]
    child = _growing_cluster_config().build()
    stack.layers[0].model.feed_forward_layer.model = child
    return model, child


def _masked_word_child(family):
    package = model_package(f"{family}/expert_linear_adaptive")
    config = package.build_configuration(
        dataset=WikiText103BertHierarchical,
        config_overrides=package.runtime_defaults_spec.parse_overrides(
            {"batch_size": 1, "sequence_length": 8, "hierarchical_max_token_bytes": 6}
        ),
    )
    model = package.build_model(config).train()
    decoder = model.word_decoder
    fixture = NeuronTestCase()
    fixture.input_dim = decoder.cfg.byte_embedding_dim
    child = replace(
        _growing_cluster_config(), neuron_config=fixture.full_sampler_neuron_config()
    ).build()
    decoder.decoder.decoder_model.layers[0].model.feed_forward_layer.model = child
    return model, child


def _masked_word_batch(first, second):
    return BertMaskedWordBatch.collate(
        [((first,), (second,), 0)],
        sequence_length=8,
        max_token_bytes=6,
        mlm_probability=1.0,
    )


@pytest.mark.parametrize("family", ["bert", "mlp_mixer"])
@pytest.mark.parametrize("training,ranks", [(True, 2), (False, 2), (True, 1)])
def test_masked_word_decoder_checks_nested_growth_even_without_targets(
    family, training, ranks
):
    model, child = _masked_word_child(family)
    decoder = model.word_decoder
    child.train(training)
    visits = []
    with (
        patch("torch.distributed.is_initialized", return_value=True),
        patch("torch.distributed.get_world_size", return_value=ranks),
        patch("torch.distributed.get_rank", return_value=0),
        patch("torch.distributed.all_reduce") as reduced,
        patch.object(decoder, "forward", wraps=decoder.forward) as decode,
        child.register_forward_pre_hook(lambda _, args: visits.append(len(args[0]))),
    ):
        for first, second, groups in (
            ("!", "?", 0),
            ("a", "b", 1),
            ("elephant", "giraffe", 0),
            ("ab", "c", 2),
        ):
            batch = _masked_word_batch(first, second)
            if training and ranks > 1:
                with pytest.raises(ValueError, match="nested"):
                    model(batch)
                decode.assert_not_called()
                reduced.assert_not_called()
                assert not visits
            else:
                output, nsp, loss = model(batch)
                assert output.logits.size(0) == batch.byte_labels.numel()
                assert output.logits.isfinite().all() and nsp.isfinite().all()
                assert loss.isfinite().all()
                assert decode.call_count == int(groups > 0)
                assert len(visits) == groups
                if not groups:
                    assert output.token_offsets.tolist() == [0]
                decode.reset_mock()
                visits.clear()


@pytest.mark.parametrize(
    ("path", "group_counts"),
    [("backbone", (0, 2, 1)), ("encoder", (0, 1, 2)), ("decoder", (0, 2, 3))],
)
def test_hierarchical_length_groups_check_children_before_any_group(path, group_counts):
    model, child = _hierarchical_child(path)
    mixed = batch_for("", "b")
    padded = replace(
        mixed,
        attention_mask=torch.zeros_like(mixed.attention_mask),
        bos_mask=torch.zeros_like(mixed.bos_mask),
    )
    batches = (padded, mixed, batch_for("a", "bb"))
    visits = []
    with (
        patch("torch.distributed.is_initialized", return_value=True),
        patch("torch.distributed.get_world_size", return_value=2),
        patch("torch.distributed.get_rank", return_value=0),
        patch("torch.distributed.all_reduce") as reduced,
        child.register_forward_pre_hook(lambda _, args: visits.append(len(args[0]))),
    ):
        for batch in batches:
            with pytest.raises(ValueError, match="nested"):
                model(batch)
        assert visits == []
        child.eval()
        for batch, count in zip(batches, group_counts, strict=True):
            assert model(batch).logits.isfinite().all()
            assert len(visits) == count
            visits.clear()
        reduced.assert_not_called()
