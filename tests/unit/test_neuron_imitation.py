from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn

from emperor.experiments.classifier import ClusterExperiment
from emperor.layers import RecurrentCompressionConfig
from emperor.linears import LinearLayerConfig
from emperor.neuron import (
    LocalLearningBatch,
    Neuron,
    NeuronClusterConfig,
    NeuronClusterOptimizerSyncCallback,
    NeuronSequenceRoutingOptions,
    NeuronUpdateOptions,
    NucleusConfig,
)
from emperor.supervision import SupervisionContext
from emperor.transformer import (
    TransformerDecoderLayerState,
    TransformerEncoderLayerConfig,
    TransformerEncoderLayerState,
)
from unit.test_neuron import ModeAwareProjectionConfig, NeuronTestCase
from unit.test_neuron_local_routing import _local_tensor_config
from unit.test_transformer import decoder_stack, encoder_stack, recurrent


class TestNeuronImitation(NeuronTestCase):
    def test_outer_optimizer_excludes_standalone_and_nested_students(self):
        class Task(ClusterExperiment):
            def _training_loss(self, batch, batch_idx):
                raise AssertionError

        for update in (NeuronUpdateOptions.BATCH, NeuronUpdateOptions.PER_VISIT):
            with self.subTest(update=update):
                cfg = _local_tensor_config()
                cfg.learning_config = replace(cfg.learning_config, update_option=update)
                host = Task(
                    SimpleNamespace(
                        experiment_config=SimpleNamespace(encoder_config=cfg)
                    )
                )
                host.encoder = cfg.build()
                host.standalone = self.neuron_config().build()
                baseline = list(map(id, host._outer_parameters()))
                site = host.encoder.cluster["neuron_1_1_1"]
                self.assertEqual(
                    id(site.nucleus.model.weight) in baseline,
                    update is NeuronUpdateOptions.BATCH,
                )
                for neuron in (site, host.standalone):
                    expected = list(
                        map(id, LocalLearningBatch.outer_parameters(neuron))
                    )
                    student = neuron.attach_student(
                        NucleusConfig(self.projection_config())
                    )
                    self.assertEqual(
                        list(map(id, LocalLearningBatch.outer_parameters(neuron))),
                        expected,
                    )
                    self.assertTrue(
                        set(student.parameters()).issubset(neuron.parameters())
                    )
                self.assertEqual(list(map(id, host._outer_parameters())), baseline)

    def test_optimizer_sync_keeps_a_late_student_separate_across_restore(self):
        cfg = NeuronClusterConfig(
            x_axis_total_neurons=1,
            y_axis_total_neurons=1,
            z_axis_total_neurons=1,
            max_steps=1,
            neuron_config=self.neuron_config(),
        )
        cluster = cfg.build()
        optimizer = torch.optim.Adam(cluster.parameters())
        trainer = SimpleNamespace(optimizers=[optimizer])
        sync = NeuronClusterOptimizerSyncCallback()
        sync.on_fit_start(trainer, cluster)
        student = cluster.cluster["neuron_1_1_1"].attach_student(
            NucleusConfig(self.projection_config())
        )
        sync.sync_optimizers(trainer, cluster)
        self.assertTrue(
            set(student.parameters()).isdisjoint(optimizer.param_groups[0]["params"])
        )
        self.assertFalse(sync.membership.post_wrap_parameter_ids)
        checkpoint = {"optimizer_states": [optimizer.state_dict()]}
        sync.on_save_checkpoint(trainer, cluster, checkpoint)

        restored = cfg.build()
        restored.cluster["neuron_1_1_1"].attach_student(student.cfg)
        restored.load_state_dict(cluster.state_dict(), strict=True)
        loader = NeuronClusterOptimizerSyncCallback()
        incorrect = torch.optim.Adam(restored.parameters())
        with self.assertRaisesRegex(
            RuntimeError, r"student parameters.*LocalLearningBatch.outer_parameters"
        ):
            loader.sync_optimizers(SimpleNamespace(optimizers=[incorrect]), restored)
        target = torch.optim.Adam(LocalLearningBatch.outer_parameters(restored))
        trainer = SimpleNamespace(optimizers=[target])
        loader.on_load_checkpoint(trainer, restored, checkpoint)
        loader.on_fit_start(trainer, restored)
        target.load_state_dict(checkpoint["optimizer_states"][0])
        loader.on_train_start(trainer, restored)
        expected = [
            id(p) for name, p in restored.named_parameters() if ".student." not in name
        ]
        self.assertEqual(list(map(id, target.param_groups[0]["params"])), expected)

    def test_attachment_never_changes_normal_visits_or_legacy_keys(self):
        neuron = self.neuron_config().build()
        self.assertIsNone(neuron.student)
        self.assertNotIn("student", neuron._modules)
        self.assertFalse(any(key.startswith("student.") for key in neuron.state_dict()))
        source = torch.randn(3, 4, requires_grad=True)
        with self.assertRaisesRegex(RuntimeError, "attach_student"):
            neuron.imitation_loss(source)
        baseline = deepcopy(neuron)
        original = neuron.nucleus
        student = neuron.attach_student(
            NucleusConfig(LinearLayerConfig(input_dim=4, output_dim=4, bias_flag=True))
        )
        self.assertIs(neuron.nucleus, original)
        self.assertIs(neuron.student, student)
        self.assertIsNot(type(original.model), type(student.model))

        with patch.object(student, "forward", side_effect=AssertionError):
            expected = baseline(source)
            actual = neuron(source)
        torch.testing.assert_close(actual, expected)
        (actual[0].sum() + actual[1].sum() + actual[3]).backward()
        self.assertIsNotNone(source.grad)
        self.assertIsNotNone(original.model.weight.grad)
        self.assertTrue(all(p.grad is None for p in student.parameters()))
        self.assertEqual(neuron.batch_counter.item(), 1)
        self.assertTrue(neuron.imitation_loss(source).requires_grad)

    def test_only_the_student_receives_gradients_and_its_error_can_reach_zero(self):
        neuron = self.neuron_config().build()
        student = neuron.attach_student(
            NucleusConfig(LinearLayerConfig(input_dim=4, output_dim=4, bias_flag=False))
        )
        weight = student.model.weight_params
        source = torch.eye(4, requires_grad=True)
        with patch.object(neuron.terminal, "forward", side_effect=AssertionError):
            loss = neuron.imitation_loss(source)
        self.assertEqual(loss.shape, ())
        self.assertGreater(loss.item(), 0)
        torch.testing.assert_close(loss, (weight - 0.25).square().mean())
        loss.backward()
        self.assertIsNone(source.grad)
        self.assertTrue(
            all(
                parameter.grad is None
                for name, parameter in neuron.named_parameters()
                if not name.startswith("student.")
            )
        )
        self.assertEqual(neuron.batch_counter.item(), 0)
        self.assertIsNotNone(weight.grad)
        # With identity inputs, the exact minimizer is one analytical step away.
        proposed = weight - (weight.numel() / 2) * weight.grad
        prediction = torch.func.functional_call(
            student, {"model.weight_params": proposed}, (source,)
        )
        torch.testing.assert_close(prediction, neuron.nucleus(source))

    def test_reference_pass_preserves_buffers_random_state_and_supervision(self):
        neuron = self.neuron_config().build()
        norm = nn.BatchNorm1d(4)
        neuron.nucleus.model = nn.Sequential(norm, nn.Dropout(0.25))
        student = neuron.attach_student(NucleusConfig(self.projection_config()))
        seen = []
        student.register_forward_pre_hook(
            lambda *_: seen.append(SupervisionContext.current())
        )
        scope = SupervisionContext(rows=torch.arange(3))
        source = torch.arange(12.0).reshape(3, 4)
        before = torch.random.get_rng_state()
        with SupervisionContext.bind(scope):
            neuron.imitation_loss(source).backward()
            self.assertIs(SupervisionContext.current(), scope)
        self.assertEqual(seen, [None])
        self.assertEqual(norm.num_batches_tracked.item(), 0)
        self.assertIsNone(norm.weight.grad)
        torch.testing.assert_close(before, torch.random.get_rng_state())

    def test_reference_pass_never_grows_or_prunes_nested_clusters(self):
        source = TransformerEncoderLayerState(hidden=torch.randn(1, 2, 4))
        for policy in ({"growth_threshold": 1}, {"pruning_threshold": 1}):
            with self.subTest(policy=policy):
                nested = NeuronClusterConfig(
                    x_axis_total_neurons=3,
                    initial_x_axis_total_neurons=1,
                    y_axis_total_neurons=1,
                    z_axis_total_neurons=1,
                    max_steps=1,
                    sequence_routing_mode=NeuronSequenceRoutingOptions.LEARNED,
                    sequence_preserve_positions=True,
                    neuron_config=self.full_sampler_neuron_config(
                        model_config=encoder_stack(4, num_layers=1)
                    ),
                    **policy,
                )
                neuron = self.full_sampler_neuron_config(model_config=nested).build()
                active = neuron.nucleus.model
                student = neuron.attach_student(
                    NucleusConfig(encoder_stack(4, num_layers=1))
                )
                original = deepcopy(active.state_dict())
                with self.assertRaisesRegex(RuntimeError, r"eval\(\).*nested clusters"):
                    neuron.imitation_loss(source)
                torch.testing.assert_close(active.state_dict(), original)
                active.eval()
                neuron.imitation_loss(source).backward()
                torch.testing.assert_close(active.state_dict(), original)
                self.assertTrue(any(p.grad is not None for p in student.parameters()))
                self.assertTrue(all(p.grad is None for p in active.parameters()))

    def test_embedding_placement_mode_empty_batches_and_strict_state_roundtrip(self):
        template = self.neuron_config(coordinate_embedding_flag=True)
        neuron = template.build().double().eval()
        config = NucleusConfig(self.projection_config(scale=0.5))
        student = neuron.attach_student(config)
        self.assertIsNot(student.cfg, config)
        self.assertFalse(student.training)
        self.assertEqual(student.model.weight.dtype, torch.float64)
        source = torch.arange(8, dtype=torch.float64).reshape(2, 4)
        embedded = source + neuron.coordinate_embedding
        expected = (0.25 * embedded.sum(-1)).square().mean()
        torch.testing.assert_close(neuron.imitation_loss(source), expected)
        empty = neuron.imitation_loss(source[:0])
        self.assertEqual(empty.item(), 0)
        empty.backward()
        torch.testing.assert_close(
            student.model.weight.grad, torch.zeros(4, 4).double()
        )

        saved = deepcopy(neuron.state_dict())
        self.assertIn("student.model.weight", saved)
        restored = template.build().double().eval()
        with self.assertRaisesRegex(RuntimeError, "student"):
            restored.load_state_dict(saved, strict=True)
        restored.attach_student(NucleusConfig(self.projection_config(scale=0)))
        restored.load_state_dict(saved, strict=True)
        torch.testing.assert_close(restored.imitation_loss(source), expected)
        torch.testing.assert_close(restored(source), neuron(source))
        restored.train()
        self.assertTrue(restored.student.training)

    def test_old_serialized_neurons_allow_late_attachment(self):
        neuron = self.neuron_config().build()
        del neuron.student
        restored = deepcopy(neuron)
        student = restored.attach_student(NucleusConfig(self.projection_config()))
        self.assertIs(restored.student, student)

    def test_different_encoder_depths_compare_only_the_valid_tokens(self):
        neuron = self.full_sampler_neuron_config(
            model_config=encoder_stack(4, num_layers=2)
        ).build()
        student = neuron.attach_student(NucleusConfig(encoder_stack(4, num_layers=1)))
        hidden = torch.randn(2, 3, 4, requires_grad=True)
        padding = torch.tensor([[False, True, False], [True, False, False]])
        previous = torch.tensor(5.0, requires_grad=True)
        source = TransformerEncoderLayerState(
            hidden, loss=previous, key_padding_mask=padding
        )
        with torch.no_grad():
            target = neuron.nucleus(replace(source)).hidden
            prediction = student(replace(source)).hidden
        loss = neuron.imitation_loss(source)
        torch.testing.assert_close(
            loss, (target[~padding] - prediction[~padding]).square().mean()
        )
        loss.backward()
        self.assertIsNone(hidden.grad)
        self.assertIsNone(previous.grad)
        self.assertIs(source.hidden, hidden)
        self.assertIs(source.loss, previous)
        self.assertTrue(all(p.grad is None for p in neuron.nucleus.parameters()))
        self.assertTrue(
            any(p.grad is not None and p.grad.abs().any() for p in student.parameters())
        )
        self.assertEqual(neuron.batch_counter.item(), 0)

        neuron.zero_grad(set_to_none=True)
        masked = replace(source, key_padding_mask=torch.ones_like(padding))
        empty = neuron.imitation_loss(masked)
        self.assertEqual(empty.item(), 0)
        empty.backward()
        for parameter in student.parameters():
            if parameter.grad is not None:
                torch.testing.assert_close(parameter.grad, torch.zeros_like(parameter))

    def test_only_training_the_student_advances_its_recurrence_schedule(self):
        template = replace(recurrent(encoder_stack(4, num_layers=1)), max_steps=5)
        neuron = self.full_sampler_neuron_config(model_config=template).build()
        student = neuron.attach_student(NucleusConfig(template))
        source = TransformerEncoderLayerState(torch.randn(2, 3, 4))
        neuron.eval()
        torch.testing.assert_close(
            neuron.imitation_loss(source), neuron.imitation_loss(source)
        )
        self.assertEqual(student.processing_iteration_schedule.active_iterations, 2)
        neuron.train()
        neuron.imitation_loss(source).backward()
        self.assertEqual(student.processing_iteration_schedule.active_iterations, 3)
        self.assertEqual(
            neuron.nucleus.processing_iteration_schedule.active_iterations, 2
        )

    def test_sequence_compressor_is_part_of_the_frozen_target(self):
        template = self.full_sampler_neuron_config(
            model_config=encoder_stack(4, num_layers=1)
        )
        template.sequence_compression_config = RecurrentCompressionConfig(max_slots=2)
        neuron = template.build().eval()
        student = neuron.attach_student(NucleusConfig(encoder_stack(4, num_layers=1)))
        source = TransformerEncoderLayerState(torch.randn(2, 5, 4))
        with torch.no_grad():
            expected = (
                (neuron(source).hidden - student(replace(source)).hidden)
                .square()
                .mean()
            )
        loss = neuron.imitation_loss(source)
        torch.testing.assert_close(loss, expected)
        loss.backward()
        self.assertTrue(
            all(p.grad is None for p in neuron.sequence_compressor.parameters())
        )
        self.assertTrue(any(p.grad is not None for p in student.parameters()))

    def test_decoder_memory_is_also_detached(self):
        neuron = self.full_sampler_neuron_config(
            model_config=decoder_stack(4, num_layers=1)
        ).build()
        student = neuron.attach_student(NucleusConfig(decoder_stack(4, num_layers=2)))
        source = TransformerDecoderLayerState(
            torch.randn(2, 3, 4, requires_grad=True),
            encoder_output=torch.randn(2, 5, 4, requires_grad=True),
        )
        neuron.imitation_loss(source).backward()
        self.assertIsNone(source.hidden.grad)
        self.assertIsNone(source.encoder_output.grad)
        self.assertTrue(all(p.grad is None for p in neuron.nucleus.parameters()))
        self.assertTrue(any(p.grad is not None for p in student.parameters()))
        with self.assertRaisesRegex(TypeError, "controller state"):
            neuron.imitation_loss(replace(source, controller_state=object()))

    def test_invalid_or_duplicate_attachment_never_replaces_a_processor(self):
        neuron = self.neuron_config().build()
        before = torch.random.get_rng_state()
        with self.assertRaisesRegex(TypeError, "NucleusConfig"):
            neuron.attach_student(self.projection_config())
        for dims in ({"input_dim": 3}, {"output_dim": 1}):
            with self.assertRaisesRegex(ValueError, "feature dimension"):
                neuron.attach_student(NucleusConfig(self.projection_config(**dims)))
        with self.assertRaisesRegex(ValueError, "trainable"):
            neuron.attach_student(NucleusConfig(ModeAwareProjectionConfig(4)))
        with self.assertRaisesRegex(ValueError, "embedding_dim"):
            neuron.attach_student(
                NucleusConfig(TransformerEncoderLayerConfig(embedding_dim=8))
            )
        config = NucleusConfig(self.projection_config())
        with (
            patch.object(NucleusConfig, "build", return_value=neuron.nucleus),
            self.assertRaisesRegex(ValueError, "independent"),
        ):
            neuron.attach_student(config)
        with (
            patch.object(NucleusConfig, "build", return_value=neuron.terminal),
            self.assertRaisesRegex(TypeError, "Nucleus"),
        ):
            neuron.attach_student(config)
        self.assertIsNone(neuron.student)
        torch.testing.assert_close(torch.random.get_rng_state(), before)
        student = neuron.attach_student(NucleusConfig(self.projection_config()))
        with self.assertRaisesRegex(RuntimeError, "already"):
            neuron.attach_student(NucleusConfig(self.projection_config()))
        self.assertIs(student, neuron.student)

    def test_rejects_broadcastable_outputs_and_misaligned_token_masks(self):
        neuron = self.neuron_config().build()
        student = neuron.attach_student(NucleusConfig(self.projection_config()))
        student.model = nn.Linear(4, 1)
        with self.assertRaisesRegex(ValueError, "input shape"):
            neuron.imitation_loss(torch.ones(2, 4))
        with (
            patch.object(student, "forward", return_value=None),
            self.assertRaisesRegex(TypeError, "tensor processing outputs"),
        ):
            neuron.imitation_loss(torch.ones(2, 4))

        state = TransformerEncoderLayerState(torch.randn(2, 3, 4))
        wrong = replace(state, key_padding_mask=torch.ones(2, 3, dtype=torch.bool))
        with (
            patch.object(neuron.nucleus, "forward", return_value=state),
            patch.object(student, "forward", return_value=wrong),
            self.assertRaisesRegex(ValueError, "token positions"),
        ):
            neuron.imitation_loss(state)
        with (
            patch.object(neuron.nucleus, "forward", return_value=state),
            patch.object(student, "forward", return_value=state.hidden),
            self.assertRaisesRegex(TypeError, "sequence state type"),
        ):
            neuron.imitation_loss(state)

    def test_student_attachment_dispatches_through_the_neuron_validator(self):
        class RejectingValidator(Neuron.VALIDATOR):
            @classmethod
            def validate_student_config(cls, model, config):
                raise ValueError("unavailable")

        class RestrictedNeuron(Neuron):
            VALIDATOR = RejectingValidator

        with self.assertRaisesRegex(ValueError, "unavailable"):
            RestrictedNeuron(self.neuron_config()).attach_student(NucleusConfig())
