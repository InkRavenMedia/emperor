import copy
import tempfile
import unittest
from pathlib import Path

import torch

from emperor.layers import (
    LayerNormPositionOptions,
    NormalizationOptions,
    RecurrentLayerConfig,
)
from emperor.neuron import NeuronClusterConfig, NeuronSequenceRoutingOptions
from emperor.transformer import TransformerEncoderLayerState
from unit.test_neuron import NeuronTestCase, ScriptedSampler
from unit.test_transformer import encoder_stack


def _route_terminal(neuron, coordinate):
    index = neuron.terminal.neuron_connections.tolist().index(list(coordinate))
    neuron.terminal.sampler = ScriptedSampler([index], [1.0])


def _visit_sequence(model, entry_index):
    model.entry_sampler = ScriptedSampler([entry_index], [1.0])
    return model(TransformerEncoderLayerState(torch.ones(2, 3, 4)))


def _distributed_local_growth_worker(rank, init_file, config):
    torch.distributed.init_process_group(
        "gloo", init_method=f"file://{init_file}", rank=rank, world_size=2
    )
    try:
        torch.manual_seed(29)
        model = config.build()
        parent_name = "neuron_2_1_1"
        child_name = "neuron_3_1_1"
        entry_sampler = model.entry_sampler
        terminal_samplers = {
            name: neuron.terminal.sampler for name, neuron in model.cluster.items()
        }

        def visit(*, restored=False):
            parent = model.cluster[parent_name]
            _route_terminal(model.cluster["neuron_1_1_1"], (1, 1, 0))
            _route_terminal(
                parent, (3, 1, 1) if child_name in model.cluster else (2, 1, 0)
            )
            _visit_sequence(model, rank)
            if restored:
                assert int(model.cluster[child_name].routed_training_calls) == 2
                assert int(model.cluster[child_name].warmup_remaining_steps) == 1

        visit()
        assert child_name not in model.cluster
        assert int(model.cluster[parent_name].routed_training_calls) == 1
        assert not model.cluster[
            parent_name
        ].nucleus.processing_iteration_schedule.complete
        visit()
        assert model.cluster[parent_name].nucleus.processing_iteration_schedule.complete
        assert int(model.cluster[parent_name].routed_training_calls) == 2
        torch.testing.assert_close(
            model.cluster[child_name].growth_parent_coordinate, torch.tensor([2, 1, 1])
        )
        visit()
        assert int(model.cluster[child_name].routed_training_calls) == 1
        assert int(model.cluster[child_name].warmup_remaining_steps) == 2

        model.entry_sampler = entry_sampler
        for name, sampler in terminal_samplers.items():
            model.cluster[name].terminal.sampler = sampler
        restored = config.build()
        restored.load_state_dict(model.state_dict())
        model = restored
        visit(restored=True)
    finally:
        torch.distributed.destroy_process_group()


class TestLocalNeuronGrowth(NeuronTestCase):
    def recurrent_cluster_config(self, *, threshold, cadence, initial_width=1):
        return NeuronClusterConfig(
            x_axis_total_neurons=3,
            y_axis_total_neurons=1,
            z_axis_total_neurons=1,
            initial_x_axis_total_neurons=initial_width,
            initial_y_axis_total_neurons=1,
            initial_z_axis_total_neurons=1,
            max_steps=1,
            max_total_growths=1,
            sequence_routing_mode=NeuronSequenceRoutingOptions.LEARNED,
            growth_local_maturity_flag=True,
            growth_threshold=threshold,
            growth_warmup_steps=3,
            neuron_config=self.full_sampler_neuron_config(
                model_config=RecurrentLayerConfig(
                    input_dim=self.input_dim,
                    output_dim=self.input_dim,
                    max_steps=2,
                    initial_iterations=1,
                    iteration_increment=1,
                    forward_calls_before_iteration_increment=cadence,
                    recurrent_normalization=NormalizationOptions.LAYER_NORM,
                    recurrent_layer_norm_position=LayerNormPositionOptions.DISABLED,
                    block_config=encoder_stack(
                        embedding_dim=self.input_dim, num_layers=1
                    ),
                )
            ),
        )

    def test_recurrent_weight_shape_is_checked_before_membership_changes(self):
        config = self.recurrent_cluster_config(threshold=2, cadence=3)
        source = config.build()
        incoming = source.state_dict()
        key = next(
            name
            for name in incoming
            if ".nucleus.model.step.block_model." in name and name.endswith(".weight")
        )
        malformed = {**incoming, key: torch.ones(3, 3, 7)}
        for assign in (False, True):
            with self.subTest(assign=assign):
                target = config.build()
                target.cluster["neuron_1_1_1"] = target.initialize_neuron(1, 1, 1)
                sites = tuple(target.cluster.items())
                original = copy.deepcopy(target.state_dict())
                parameter_ids = list(map(id, target.parameters()))
                with self.assertRaisesRegex(RuntimeError, "size mismatch"):
                    target.load_state_dict(malformed, strict=True, assign=assign)
                self.assertEqual(tuple(target.cluster.items()), sites)
                self.assertEqual(list(map(id, target.parameters())), parameter_ids)
                self.assertFalse(target.checkpoint_removed_parameter_ids)
                torch.testing.assert_close(
                    target.state_dict(), original, rtol=0, atol=0
                )

                legacy = {
                    name.replace(".model.step.", ".model."): value
                    for name, value in incoming.items()
                }
                target.load_state_dict(legacy, strict=True)
                torch.testing.assert_close(
                    target.state_dict(), incoming, rtol=0, atol=0
                )

    def test_recurrent_additional_load_hook_can_still_reshape_a_weight(self):
        config = self.recurrent_cluster_config(threshold=2, cadence=3)
        source = config.build()
        target = config.build()
        target.cluster["neuron_1_1_1"] = target.initialize_neuron(1, 1, 1)
        child = target.cluster["neuron_2_1_1"].nucleus.model
        checkpoint = source.state_dict()
        key = next(
            name
            for name in checkpoint
            if ".nucleus.model.step.block_model." in name and name.endswith(".weight")
        )
        expected = checkpoint[key]
        checkpoint[key] = expected.reshape(1, -1, 1)
        calls = []

        def reshape_weight(module, state, prefix, *_):
            calls.append(prefix)
            state[key] = state[key].reshape_as(expected)

        with child.register_load_state_dict_pre_hook(reshape_weight):
            target.load_state_dict(checkpoint, strict=True)
        self.assertEqual(calls, ["cluster.neuron_2_1_1.nucleus.model."])
        torch.testing.assert_close(
            target.state_dict(), source.state_dict(), rtol=0, atol=0
        )

    def test_routed_training_threshold_and_settled_standard_depth_are_independent(self):
        for threshold, cadence in ((1, 3), (3, 1)):
            with self.subTest(threshold=threshold, cadence=cadence):
                model = self.recurrent_cluster_config(
                    threshold=threshold, cadence=cadence
                ).build()
                parent = model.cluster["neuron_2_1_1"]
                _route_terminal(parent, (2, 1, 0))

                _visit_sequence(model, 0)
                self.assertEqual(len(model.cluster), 1)
                self.assertEqual(int(parent.routed_training_calls), 1)
                self.assertEqual(
                    parent.nucleus.processing_iteration_schedule.complete, cadence == 1
                )

                model.eval()
                _visit_sequence(model, 0)
                _visit_sequence(model, 0)
                self.assertEqual(int(parent.routed_training_calls), 1)
                self.assertEqual(
                    parent.nucleus.processing_iteration_schedule.complete, cadence == 1
                )

                model.train()
                _visit_sequence(model, 0)
                self.assertEqual(len(model.cluster), 1)
                _visit_sequence(model, 0)
                self.assertEqual(len(model.cluster), 2)

    @unittest.skipUnless(
        torch.distributed.is_available() and torch.distributed.is_gloo_available(),
        "gloo process group support is required",
    )
    def test_asymmetric_routes_share_maturity_birth_and_warmup_after_restore(self):
        config = self.recurrent_cluster_config(threshold=2, cadence=2, initial_width=2)
        with tempfile.TemporaryDirectory() as temp_dir:
            torch.multiprocessing.spawn(
                _distributed_local_growth_worker,
                args=(str(Path(temp_dir) / "rendezvous"), config),
                nprocs=2,
                join=True,
            )

    def test_newborn_blocks_only_the_parents_that_can_reach_it(self):
        model = NeuronClusterConfig(
            x_axis_total_neurons=10,
            y_axis_total_neurons=10,
            z_axis_total_neurons=1,
            initial_x_axis_total_neurons=3,
            initial_y_axis_total_neurons=3,
            initial_z_axis_total_neurons=1,
            max_steps=1,
            growth_threshold=1,
            growth_local_maturity_flag=True,
            growth_warmup_steps=3,
            neuron_config=self.full_sampler_neuron_config(),
        ).build()
        entry_grid = model.entry_coordinates.clone()
        for neuron in model.cluster.values():
            # Every offset with z=0 is outside the grid.
            terminal_index = next(
                index
                for index, (_, _, z) in enumerate(neuron.terminal.neuron_connections)
                if int(z) == 0
            )
            neuron.terminal.sampler = ScriptedSampler([terminal_index], [1.0])

        def visit(*positions):
            indices = [entry_grid.tolist().index([x, y, 1]) for x, y in positions]
            model.entry_sampler = ScriptedSampler(
                indices, [1 / len(indices)] * len(indices)
            )
            model(torch.ones(self.batch_size, self.input_dim))

        visit((6, 5))  # N6 cannot grow by itself.
        visit((6, 5))
        self.assertEqual(len(model.cluster), 9)
        visit((5, 4), (6, 4), (5, 6), (6, 6))
        self.assertEqual(len(model.cluster), 9)
        visit((5, 5))

        newborn = model.cluster["neuron_7_5_1"]
        torch.testing.assert_close(
            newborn.growth_parent_coordinate, torch.tensor([6, 5, 1])
        )
        self.assertEqual(int(model.cluster["neuron_6_5_1"].routed_training_calls), 2)
        visit((6, 4))  # N3's diagonal neighbor N10 is still immature.
        self.assertEqual(int(newborn.routed_training_calls), 0)
        self.assertEqual(len(model.cluster), 10)

        visit((4, 5))
        visit((4, 5))
        visit((4, 4), (4, 6))  # Complete the neighborhood around N4.
        left_newborn = model.cluster["neuron_3_5_1"]
        torch.testing.assert_close(
            left_newborn.growth_parent_coordinate, torch.tensor([4, 5, 1])
        )
        self.assertEqual(len(model.cluster), 11)
        torch.testing.assert_close(model.entry_coordinates, entry_grid)

    def test_pruning_protects_a_birth_parent_until_its_child_is_gone(self):
        model = NeuronClusterConfig(
            x_axis_total_neurons=5,
            y_axis_total_neurons=1,
            z_axis_total_neurons=1,
            initial_x_axis_total_neurons=1,
            initial_y_axis_total_neurons=1,
            initial_z_axis_total_neurons=1,
            max_steps=1,
            max_total_growths=3,
            pruning_threshold=1,
            growth_local_maturity_flag=True,
            growth_threshold=2,
            growth_warmup_steps=3,
            neuron_config=self.full_sampler_neuron_config(),
        ).build()
        entry = model.cluster["neuron_3_1_1"]
        model.entry_sampler = ScriptedSampler([0], [1.0])
        signal = torch.ones(self.batch_size, self.input_dim)
        _route_terminal(entry, (3, 1, 0))
        for _ in range(2):
            model(signal)
        parent = model.cluster["neuron_2_1_1"]
        _route_terminal(entry, (2, 1, 1))
        for _ in range(3):
            model(signal)
        warming = model.cluster["neuron_1_1_1"]
        torch.testing.assert_close(
            warming.growth_parent_coordinate, torch.tensor([2, 1, 1])
        )

        parent.atrophy_counter.fill_(4)
        _route_terminal(entry, (3, 1, 0))
        model(signal)
        self.assertIn("neuron_2_1_1", model.cluster)
        self.assertNotIn("neuron_1_1_1", model.cluster)
        model(signal)
        self.assertNotIn("neuron_2_1_1", model.cluster)
