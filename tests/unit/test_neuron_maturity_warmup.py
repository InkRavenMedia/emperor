from dataclasses import replace
from unittest.mock import patch

import torch
from torch import nn

from emperor.layers import LayerState
from emperor.neuron import NeuronClusterConfig, NeuronSequenceRoutingOptions
from emperor.nn import ForwardSchedule, ForwardScheduleCounterOptions
from emperor.transformer import TransformerEncoderLayerState
from unit.test_neuron import NeuronTestCase, ScriptedNeuron, ScriptedSampler
from unit.test_transformer import encoder_stack


class _WarmupNeuron(ScriptedNeuron):
    def __init__(self, *, target: int, offset: float) -> None:
        super().__init__(routes=[[target, 1, 1]], probabilities=[1.0], delta=[0.0])
        self.offset = nn.Parameter(torch.tensor(offset))
        self.register_buffer(
            "routed_training_calls", torch.zeros((), dtype=torch.int64)
        )
        self.register_buffer(
            "forward_call_progress", torch.zeros((), dtype=torch.int64)
        )
        self.schedule = ForwardSchedule(self)
        self.sequence_residual = None

    def process_signal_state(self, input):
        counter = ForwardScheduleCounterOptions.FORWARD_CALL_PROGRESS
        self.schedule.set_value(counter, self.schedule.value(counter) + 1)
        hidden = self.process_signal(input) + self.offset
        return LayerState(hidden=hidden, loss=self.offset.square())

    def forward(self, state):
        result = self.process_signal_state(state.hidden)
        return replace(state, hidden=result.hidden, loss=result.loss)


class TestNeuronMaturityWarmup(NeuronTestCase):
    def warmup_cluster(self, *, beam_width=1, sequence=False):
        sequence_model = (
            encoder_stack(embedding_dim=self.input_dim, num_layers=1)
            if sequence
            else None
        )
        cluster = NeuronClusterConfig(
            x_axis_total_neurons=3,
            y_axis_total_neurons=1,
            z_axis_total_neurons=1,
            max_steps=1,
            growth_threshold=100,
            growth_local_maturity_flag=True,
            growth_warmup_steps=4,
            beam_width=beam_width,
            sequence_routing_mode=(
                NeuronSequenceRoutingOptions.LEARNED if sequence else None
            ),
            sequence_preserve_positions=True if sequence else None,
            neuron_config=self.full_sampler_neuron_config(model_config=sequence_model),
        ).build()
        cluster.entry_sampler = ScriptedSampler(indices=[0], probabilities=[1.0])
        entry = _WarmupNeuron(target=2, offset=0.0)
        child = _WarmupNeuron(target=2, offset=8.0)
        parent = _WarmupNeuron(target=3, offset=4.0)
        child.register_buffer("growth_parent_coordinate", torch.tensor([3, 1, 1]))
        child.register_buffer("warmup_remaining_steps", torch.tensor(4))
        cluster.cluster.update(
            {"neuron_1_1_1": entry, "neuron_2_1_1": child, "neuron_3_1_1": parent}
        )
        return cluster, entry, child, parent

    def test_grouped_tensor_visit_warms_from_its_detached_birth_parent(self):
        cluster, entry, child, parent = self.warmup_cluster()
        incoming = torch.full((2, self.input_dim), 2.0, requires_grad=True)

        observation_counter = torch.zeros((), dtype=torch.int64)
        parent.register_buffer(
            "observation_counter", observation_counter, persistent=False
        )
        process_signal_state = parent.process_signal_state

        def observe_parent(input):
            parent.observation_counter.add_(1)
            torch.rand(())
            return process_signal_state(input)

        rng_before = torch.random.get_rng_state()
        with patch.object(parent, "process_signal_state", side_effect=observe_parent):
            output, loss = cluster(incoming)

        torch.testing.assert_close(output, torch.full_like(incoming, 7.0))
        torch.testing.assert_close(loss, torch.tensor(64.0))
        output.sum().backward()
        torch.testing.assert_close(
            child.offset.grad, torch.tensor(incoming.numel() / 4)
        )
        torch.testing.assert_close(incoming.grad, torch.full_like(incoming, 0.25))
        self.assertIsNone(parent.offset.grad)
        self.assertEqual(int(child.routed_training_calls), 1)
        self.assertEqual(int(parent.routed_training_calls), 0)
        self.assertEqual(int(parent.batch_counter), 0)
        self.assertEqual(int(parent.forward_call_progress), 0)
        self.assertIs(parent.observation_counter, observation_counter)
        self.assertEqual(int(observation_counter), 0)
        torch.testing.assert_close(torch.random.get_rng_state(), rng_before)

        cluster.eval()
        repeated_eval, _ = cluster(incoming)
        torch.testing.assert_close(repeated_eval, torch.full_like(incoming, 8.0))
        self.assertEqual(int(child.routed_training_calls), 1)
        self.assertEqual(int(child.forward_call_progress), 1)

        cluster.train()
        entry.routes[0, 0] = 9
        cluster(incoming)
        self.assertEqual(int(child.routed_training_calls), 1)
        entry.routes[0, 0] = 2
        with patch.object(
            parent, "process_signal_state", wraps=parent.process_signal_state
        ) as process_parent:
            for expected in (8.0, 9.0, 10.0, 10.0):
                output, _ = cluster(incoming)
                torch.testing.assert_close(output, torch.full_like(incoming, expected))
        self.assertEqual(process_parent.call_count, 2)
        self.assertEqual(int(child.routed_training_calls), 5)

    def test_tensor_top_k_counts_each_evaluated_neuron_once(self):
        cluster, entry, child, parent = self.warmup_cluster()
        entry.routes = torch.tensor([[3, 1, 1], [2, 1, 1]])
        entry.probabilities = torch.tensor([0.75, 0.25])

        output, loss, trace = cluster(
            torch.full((2, self.input_dim), 2.0), return_trace=True
        )

        torch.testing.assert_close(output, torch.full_like(output, 6.25))
        torch.testing.assert_close(loss, torch.tensor(80.0))
        torch.testing.assert_close(
            trace.steps[0].chosen_branch_indices, torch.tensor([0, 0])
        )
        self.assertEqual(int(child.routed_training_calls), 1)
        self.assertEqual(int(child.forward_call_progress), 1)
        self.assertEqual(int(parent.routed_training_calls), 1)
        self.assertEqual(int(parent.forward_call_progress), 1)

    def test_parent_reference_preserves_buffers_saved_by_a_real_route_for_backward(
        self,
    ):
        cluster, entry, _, parent = self.warmup_cluster()
        entry.routes = torch.tensor([[3, 1, 1], [2, 1, 1]])
        entry.probabilities = torch.tensor([0.75, 0.25])
        parent.normalization = nn.BatchNorm1d(self.input_dim)
        original_mean = parent.normalization.running_mean
        parent.register_buffer("shared_running_mean", original_mean, persistent=False)
        process_signal_state = parent.process_signal_state
        running_means = []

        def normalize_parent(input):
            result = process_signal_state(input)
            self.assertIs(parent.normalization.running_mean, parent.shared_running_mean)
            running_means.append(parent.normalization.running_mean)
            return replace(result, hidden=parent.normalization(result.hidden))

        incoming = torch.arange(8, dtype=torch.float32).reshape(2, 4).requires_grad_()
        with patch.object(parent, "process_signal_state", side_effect=normalize_parent):
            output, loss = cluster(incoming)

        (output.square().sum() + loss).backward()
        self.assertTrue(torch.isfinite(incoming.grad).all())
        self.assertEqual(len(running_means), 2)
        self.assertIs(running_means[0], original_mean)
        self.assertIsNot(running_means[1], original_mean)
        self.assertIs(parent.normalization.running_mean, original_mean)
        self.assertIs(parent.shared_running_mean, original_mean)
        self.assertEqual(int(parent.normalization.num_batches_tracked), 1)

    def test_multiple_visits_in_one_forward_use_the_next_warmup_weight(self):
        for beam_width in (1, 2):
            with self.subTest(beam_width=beam_width):
                cluster, _, child, parent = self.warmup_cluster(beam_width=beam_width)
                cluster.max_steps = 2
                incoming = torch.full((2, self.input_dim), 2.0)

                output, _ = cluster(incoming)

                torch.testing.assert_close(output, torch.full_like(incoming, 13.0))
                self.assertEqual(int(child.routed_training_calls), 2)
                self.assertEqual(int(parent.routed_training_calls), 0)

    def test_learned_sequence_warmup_reuses_values_and_masks_with_or_without_beams(
        self,
    ):
        for beam_width in (1, 2):
            with self.subTest(beam_width=beam_width):
                cluster, _, child, parent = self.warmup_cluster(
                    beam_width=beam_width, sequence=True
                )
                hidden = torch.arange(24, dtype=torch.float32).reshape(2, 3, 4)
                padding = torch.tensor([[False, True, False], [True, False, False]])
                attention = torch.ones((3, 3), dtype=torch.bool).triu(diagonal=1)
                state = TransformerEncoderLayerState(
                    hidden, key_padding_mask=padding, attention_mask=attention
                )
                child_inputs = []
                parent_inputs = []
                child.register_forward_pre_hook(
                    lambda _, args, captured=child_inputs: captured.append(args[0])
                )
                parent.register_forward_pre_hook(
                    lambda _, args, captured=parent_inputs: captured.append(args[0])
                )

                result = cluster(state)

                torch.testing.assert_close(
                    result.hidden, (hidden + 5.0).masked_fill(padding.unsqueeze(-1), 0)
                )
                torch.testing.assert_close(result.key_padding_mask, padding)
                torch.testing.assert_close(result.loss, torch.tensor(64.0))
                self.assertEqual(len(child_inputs), 1)
                self.assertEqual(len(parent_inputs), 1)
                torch.testing.assert_close(
                    parent_inputs[0].hidden, child_inputs[0].hidden
                )
                torch.testing.assert_close(parent_inputs[0].attention_mask, attention)
                torch.testing.assert_close(parent_inputs[0].key_padding_mask, padding)
                self.assertEqual(int(child.routed_training_calls), 1)
                self.assertEqual(int(parent.routed_training_calls), 0)
