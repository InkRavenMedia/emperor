from __future__ import annotations

import os
import tempfile
import unittest
from contextvars import copy_context
from dataclasses import replace
from unittest.mock import patch
from weakref import WeakValueDictionary

import pytest
import torch
from torch import Tensor, nn

from emperor.compression import (
    CompressionOptions,
    PatchLayoutConfig,
    RestorationOptions,
)
from emperor.halting import HaltingHiddenStateModeOptions
from emperor.layers import (
    LayerNormPositionOptions,
    NormalizationOptions,
    RecurrentCompressionConfig,
    RecurrentLayerConfig,
)
from emperor.neuron import (
    NeuronClusterConfig,
    NeuronSequenceRoutingOptions,
)
from emperor.transformer import TransformerEncoderLayerState
from unit.test_neuron import NeuronTestCase, ScriptedNeuron, ScriptedSampler
from unit.test_neuron_routing_integrity import _act
from unit.test_transformer import encoder_stack


def _sequential_config(*, compression=None, growth=None, pruning=None, sites=1):
    fixture = NeuronTestCase()
    inner = NeuronClusterConfig(
        x_axis_total_neurons=1,
        y_axis_total_neurons=1,
        z_axis_total_neurons=1,
        max_steps=1,
        sequence_routing_mode=NeuronSequenceRoutingOptions.LEARNED,
        neuron_config=fixture.full_sampler_neuron_config(
            model_config=encoder_stack(embedding_dim=4, num_layers=1)
        ),
        growth_threshold=growth,
        pruning_threshold=pruning,
    )
    site = fixture.full_sampler_neuron_config(model_config=inner)
    site.sequence_compression_config = compression
    return replace(
        inner,
        x_axis_total_neurons=sites,
        neuron_config=site,
        sequence_routing_mode=NeuronSequenceRoutingOptions.SEQUENTIAL,
        growth_threshold=None,
        pruning_threshold=None,
    )


def _sequential_parent(**options):
    return _sequential_config(**options).build()


def _conditional_encoder(path):
    cfg = _sequential_config(growth=99)
    inner = cfg.neuron_config.nucleus_config.model_config
    encoder = encoder_stack(embedding_dim=4, num_layers=2)
    compression = RecurrentCompressionConfig(max_slots=2)
    if path.startswith("recurrent"):
        config = RecurrentLayerConfig(
            input_dim=4,
            output_dim=4,
            max_steps=2,
            initial_iterations=2,
            iteration_increment=1,
            forward_calls_before_iteration_increment=90,
            no_gradient_transition_count=1 if path == "recurrent last gate" else 0,
            recurrent_normalization=NormalizationOptions.LAYER_NORM,
            recurrent_layer_norm_position=LayerNormPositionOptions.DISABLED,
            block_config=encoder,
        )
        if path == "recurrent compression":
            config.compression_config = compression
        if path in ("recurrent halting", "recurrent last gate"):
            config.halting_config = _act(HaltingHiddenStateModeOptions.RAW, minimum=1)
        recurrent = config.build()
        recurrent.step.block_model = child = inner.build()
        return recurrent, child

    if path == "stack compression":
        encoder.compression_config = compression
    if path == "layer compression":
        encoder.layer_config.compression_config = compression
    if path in ("shared halting", "shared first layer"):
        encoder.shared_halting_config = _act(
            HaltingHiddenStateModeOptions.RAW, minimum=1
        )
    stack = encoder.build()
    child = replace(
        inner,
        sequence_routing_mode=None,
        neuron_config=NeuronTestCase().full_sampler_neuron_config(),
    ).build()
    layer = 0 if path == "shared first layer" else 1
    stack.layers[layer].model.feed_forward_layer.model = child
    return stack, child


@pytest.mark.parametrize(
    "path",
    [
        "recurrent compression",
        "recurrent halting",
        "layer compression",
        "stack compression",
        "shared halting",
    ],
)
def test_conditional_encoder_checks_live_children_even_outside_a_neuron(path):
    encoder, child = _conditional_encoder(path)
    outer = _sequential_parent()
    site = next(iter(outer.cluster.values()))
    site.nucleus.model = encoder
    with (
        patch("torch.distributed.is_initialized", return_value=True),
        patch("torch.distributed.get_world_size", return_value=2),
        patch("torch.distributed.get_rank", return_value=0),
        patch("torch.distributed.all_reduce") as reduced,
        patch.object(child, "forward", wraps=child.forward) as visited,
    ):
        for owner in (outer, site, encoder):
            for lengths in ([3, 3], [2, 3], [0, 0], []):
                padding = torch.tensor(lengths)[:, None] <= torch.arange(3)
                state = TransformerEncoderLayerState(
                    torch.randn(len(lengths), 3, 4),
                    key_padding_mask=padding if padding.any() else None,
                )
                if path == "shared halting" and not lengths:
                    with pytest.raises(RuntimeError, match="runtime batch size"):
                        owner(state)
                    continue
                with pytest.raises(ValueError, match="nested"):
                    owner(state)
        visited.assert_not_called()
        reduced.assert_not_called()
        child.eval()
        output = outer(TransformerEncoderLayerState(torch.randn(2, 3, 4)))
        assert output.hidden.isfinite().all()
        assert visited.call_count > 0
        reduced.assert_not_called()


@pytest.mark.parametrize(
    ("path", "calls"),
    [
        ("recurrent fixed", 2),
        ("fixed", 1),
        ("recurrent last gate", 2),
        ("shared first layer", 1),
    ],
)
def test_unconditional_encoders_allow_synchronized_children(path, calls):
    encoder, _ = _conditional_encoder(path)
    with (
        patch("torch.distributed.is_initialized", return_value=True),
        patch("torch.distributed.get_world_size", return_value=2),
        patch("torch.distributed.get_rank", return_value=0),
        patch("torch.distributed.all_reduce") as reduced,
    ):
        for padding in (None, torch.ones((2, 3), dtype=torch.bool)):
            reduced.reset_mock()
            state = TransformerEncoderLayerState(
                torch.randn(2, 3, 4), key_padding_mask=padding
            )
            assert encoder(state).hidden.isfinite().all()
            assert reduced.call_count == calls


@pytest.mark.parametrize(
    "method,restoration",
    [
        (method, restoration)
        for method in CompressionOptions
        for restoration in RestorationOptions
        if method is not CompressionOptions.DYNAMIC_CHUNK
        or restoration is RestorationOptions.DECOMPRESS
    ],
)
def test_compressed_sequential_routes_reject_conditional_collectives_before_visits(
    method, restoration
):
    compression = RecurrentCompressionConfig(
        max_slots=2, option=method, restoration_option=restoration
    )
    if method is CompressionOptions.SUPER_TOKEN:
        compression.patch_layout = PatchLayoutConfig(rows=1, columns=3)
    if compression.requires_fixed_sequence:
        compression.sequence_length = 3
    parent = _sequential_parent(compression=compression, growth=99)
    site = next(iter(parent.cluster.values()))
    inner = site.nucleus.model
    state = TransformerEncoderLayerState(torch.randn(2, 3, 4))
    empty = TransformerEncoderLayerState(torch.empty(0, 3, 4))
    with (
        patch("torch.distributed.is_initialized", return_value=True),
        patch("torch.distributed.get_world_size", return_value=2),
        patch("torch.distributed.all_reduce") as reduced,
    ):
        for owner in (parent, site):
            for value in (state, empty):
                with pytest.raises(ValueError, match="nested"):
                    owner(value)
        reduced.assert_not_called()
        assert site.batch_counter.item() == 0
        inner.eval()
        assert parent(state).hidden.isfinite().all()
        assert parent(empty).hidden.shape == empty.hidden.shape
        reduced.assert_not_called()


def test_length_buckets_allow_a_fixed_child_beside_an_unconditional_dynamic_one():
    parent = _sequential_parent(
        compression=RecurrentCompressionConfig(max_slots=2), pruning=99, sites=2
    )
    first, second = parent.cluster.values()
    first.sequence_compressor = None
    padding = torch.tensor([[False, False, True], [False, False, False]])
    state = TransformerEncoderLayerState(torch.randn(2, 3, 4), key_padding_mask=padding)
    with (
        patch("torch.distributed.is_initialized", return_value=True),
        patch("torch.distributed.get_world_size", return_value=2),
        patch("torch.distributed.all_reduce") as reduced,
    ):
        with pytest.raises(ValueError, match="nested"):
            parent(state)
        reduced.assert_not_called()
        assert first.batch_counter.item() == second.batch_counter.item() == 0
        second.nucleus.model.pruning_threshold = None
        assert parent(state).hidden.isfinite().all()
        assert reduced.call_count == 1
        second.nucleus.model.pruning_threshold = 99
        with patch("torch.distributed.get_world_size", return_value=1):
            assert parent(state).hidden.isfinite().all()


class _ClusterMemory(nn.Module):
    def __init__(self):
        super().__init__()
        self.nested = NeuronClusterConfig(
            x_axis_total_neurons=1,
            y_axis_total_neurons=1,
            z_axis_total_neurons=1,
            max_steps=1,
            growth_threshold=99,
            neuron_config=NeuronTestCase().neuron_config(),
        ).build()

    def forward(self, inputs):
        return self.nested(inputs)[0]


def test_sequential_axons_cannot_skip_a_collective_on_an_empty_peer():
    parent = _sequential_parent()
    site = next(iter(parent.cluster.values()))
    site.axons.memory_model = memory = _ClusterMemory()
    hidden = torch.randn(2, 3, 4)
    with (
        patch("torch.distributed.is_initialized", return_value=True),
        patch("torch.distributed.get_world_size", return_value=2),
        patch("torch.distributed.all_reduce") as reduced,
    ):
        for masked in (None, True, False):
            padding = None if masked is None else torch.full((2, 3), masked)
            state = TransformerEncoderLayerState(hidden, key_padding_mask=padding)
            for owner in (parent, site):
                with pytest.raises(ValueError, match="nested"):
                    owner(state)
            with pytest.raises(ValueError, match="nested"):
                site.axons.process_sequence(hidden, padding)
        reduced.assert_not_called()
        assert site.batch_counter.item() == 0
        memory.nested.eval()
        assert parent(state).hidden.isfinite().all()
        reduced.assert_not_called()


def test_conditional_check_distinguishes_wrapped_sites_and_their_unconditional_peers():
    parent = _sequential_parent(growth=99, sites=2)
    first, second = parent.cluster.values()
    parent.cluster[list(parent.cluster)[1]] = nn.Sequential(second)
    state = TransformerEncoderLayerState(torch.randn(2, 3, 4))
    with (
        patch("torch.distributed.is_initialized", return_value=True),
        patch("torch.distributed.get_world_size", return_value=2),
        patch("torch.distributed.all_reduce") as reduced,
    ):
        assert parent(state).hidden.isfinite().all()
        assert reduced.call_count == 2
        second.sequence_compressor = (
            _sequential_config(compression=RecurrentCompressionConfig(max_slots=2))
            .neuron_config.build()
            .sequence_compressor
        )
        with pytest.raises(ValueError, match="nested"):
            parent(state)
        assert int(first.batch_counter) == int(second.batch_counter) == 1
        assert reduced.call_count == 2


@pytest.mark.parametrize("fail", [False, True])
def test_sole_cluster_skips_sequence_scans_only_during_its_own_route(fail):
    from emperor._validation import DistributedForward

    with (
        patch.object(
            DistributedForward, "_DistributedForward__instances", WeakValueDictionary()
        ),
        patch("torch.distributed.is_initialized", return_value=True),
        patch("torch.distributed.get_world_size", return_value=2),
        patch("torch.distributed.all_reduce") as reduced,
    ):
        config = _sequential_config(
            compression=RecurrentCompressionConfig(max_slots=2), growth=99
        )
        caller = config.neuron_config.build()
        inner = caller.nucleus.model
        site = next(iter(inner.cluster.values()))
        site.sequence_compressor = compressor = caller.sequence_compressor
        state = TransformerEncoderLayerState(torch.randn(2, 3, 4))
        contexts = []

        def capture_context(module, args):
            contexts.append(copy_context())

        with (
            site.register_forward_pre_hook(capture_context),
            patch.object(compressor, "modules", wraps=compressor.modules) as scan,
        ):
            if fail:
                with (
                    patch.object(site, "forward", side_effect=RuntimeError("aborted")),
                    pytest.raises(RuntimeError, match="aborted"),
                ):
                    inner(state)
            else:
                assert inner(state).hidden.isfinite().all()
            scan.assert_not_called()
        with pytest.raises(ValueError, match="nested"):
            caller(state)
        with pytest.raises(ValueError, match="nested"):
            contexts[0].run(caller, state)
        assert reduced.call_count == int(not fail)


def _initialize_process_group(rank: int, world_size: int, init_file: str) -> None:
    torch.distributed.init_process_group(
        backend="gloo",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=world_size,
    )


def _assert_equal_across_ranks(world_size: int, value, label: str) -> None:
    gathered_values = [None] * world_size
    torch.distributed.all_gather_object(gathered_values, value)
    assert all(value == gathered_values[0] for value in gathered_values), (
        f"{label} diverged across ranks: {gathered_values}"
    )


def _assert_tensors_equal_across_ranks(
    world_size: int,
    tensors: dict[str, Tensor],
    label: str,
) -> None:
    gathered_tensors = [None] * world_size
    torch.distributed.all_gather_object(gathered_tensors, tensors)
    reference = gathered_tensors[0]
    for rank_index, rank_tensors in enumerate(gathered_tensors[1:], start=1):
        assert rank_tensors.keys() == reference.keys(), (
            f"{label} keys diverged on rank {rank_index}"
        )
        for name, reference_tensor in reference.items():
            assert torch.equal(rank_tensors[name], reference_tensor), (
                f"{label} diverged for {name} on rank {rank_index}"
            )


def _distributed_forward_worker(
    rank: int,
    world_size: int,
    init_file: str,
    config: NeuronClusterConfig,
) -> None:
    _initialize_process_group(rank, world_size, init_file)
    try:
        torch.manual_seed(0)
        model = config.build()
        parent_delta = [1.0, 2.0, 3.0, 4.0]
        parent = ScriptedNeuron(
            routes=[[2, 1, 1]],
            probabilities=[1.0],
            delta=parent_delta,
        )
        model.cluster = nn.ModuleDict({"neuron_1_1_1": parent})
        model.entry_sampler = ScriptedSampler(indices=[0], probabilities=[1.0])

        torch.manual_seed(100 + rank)
        input_batch = torch.tensor(
            [
                [0.0, 1.0, 2.0, 3.0],
                [4.0, 5.0, 6.0, 7.0],
            ]
        )
        expected_pre_growth_output = input_batch + torch.tensor(parent_delta)

        output, auxiliary_loss = model(input_batch)

        torch.testing.assert_close(output, expected_pre_growth_output)
        torch.testing.assert_close(auxiliary_loss, torch.tensor(0.0))
        assert sorted(model.cluster) == ["neuron_1_1_1", "neuron_2_1_1"]
        assert model.growth_counters_are_global
        assert int(model.cluster["neuron_1_1_1"].batch_counter) == 0
        assert int(model.cluster["neuron_2_1_1"].batch_counter) == 0

        grown_neuron_state = {
            name: value.detach().cpu().clone()
            for name, value in model.cluster["neuron_2_1_1"].state_dict().items()
        }
        _assert_tensors_equal_across_ranks(
            world_size,
            grown_neuron_state,
            "seeded grown-neuron state",
        )
        _assert_equal_across_ranks(
            world_size,
            sorted(model.cluster),
            "post-growth topology",
        )

        model(input_batch)

        second_topology = sorted(model.cluster)
        second_counters = {
            name: int(neuron.batch_counter) for name, neuron in model.cluster.items()
        }
        assert second_topology == ["neuron_1_1_1", "neuron_2_1_1"]
        _assert_equal_across_ranks(
            world_size,
            second_topology,
            "no-growth topology",
        )
        _assert_equal_across_ranks(
            world_size,
            second_counters,
            "global batch counters",
        )
    finally:
        torch.distributed.destroy_process_group()


@unittest.skipUnless(
    torch.distributed.is_available() and torch.distributed.is_gloo_available(),
    "gloo process group support is required",
)
class TestDistributedTopologyForward(NeuronTestCase):
    def test_real_cluster_growth_is_seeded_identically_and_ordered(self) -> None:
        config = NeuronClusterConfig(
            x_axis_total_neurons=2,
            y_axis_total_neurons=1,
            z_axis_total_neurons=1,
            initial_x_axis_total_neurons=1,
            initial_y_axis_total_neurons=1,
            initial_z_axis_total_neurons=1,
            max_steps=1,
            growth_threshold=1,
            max_total_growths=1,
            neuron_config=self.full_sampler_neuron_config(),
        )

        with tempfile.TemporaryDirectory() as temporary_directory:
            init_file = os.path.join(temporary_directory, "process_group_init")
            torch.multiprocessing.spawn(
                _distributed_forward_worker,
                args=(2, init_file, config),
                nprocs=2,
                join=True,
            )


if __name__ == "__main__":
    unittest.main()
