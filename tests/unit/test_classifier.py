import unittest
from dataclasses import FrozenInstanceError, fields
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn as nn

from emperor.config import ModelConfig
from emperor.experiments.classifier import ClassifierExperiment
from emperor.experiments.classifier._diagnostics import _ClassifierDiagnostics
from emperor.experiments.classifier._epoch_metrics import _ClassifierEpochMetrics
from emperor.experiments.classifier._metrics import ClassifierMetricsLogger
from emperor.experiments.classifier._records import ClassifierStepOutput
from emperor.experiments.classifier._validation_examples import (
    _ClassifierValidationExamples,
)


class HealthProbeClassifier(ClassifierExperiment):
    def __init__(self):
        super().__init__(ModelConfig(input_dim=1, output_dim=2, learning_rate=1e-3))
        self.probe = nn.Parameter(torch.tensor([3.0, 4.0]))
        self.bad_probe = nn.Parameter(torch.tensor([0.0, 0.0]))

    def forward(self, X):
        return torch.zeros(X.size(0), self.num_classes, device=X.device)


class LifecycleProbeClassifier(ClassifierExperiment):
    def __init__(self) -> None:
        super().__init__(ModelConfig(input_dim=4, output_dim=2, learning_rate=1e-3))
        self.scale = nn.Parameter(torch.tensor(1.0))
        self.register_buffer(
            "fixed_logits",
            torch.tensor([[4.0, 0.0], [4.0, 0.0]]),
        )
        self.forward_calls = []
        self.log_calls = []

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        self.forward_calls.append(inputs)
        return self.fixed_logits[: inputs.size(0)] * self.scale

    def log_dict(self, payload, **kwargs) -> None:
        self.log_calls.append((payload, kwargs))


class EmptyHealthProbeClassifier(LifecycleProbeClassifier):
    def optimizer_health_metrics(self, optimizer) -> dict[str, torch.Tensor]:
        return {}


class AuxiliaryLossProbeClassifier(ClassifierExperiment):
    def __init__(self):
        super().__init__(ModelConfig(input_dim=1, output_dim=2, learning_rate=1e-3))
        self.auxiliary_loss = torch.tensor(0.25)

        def fail_item():
            raise AssertionError("auxiliary loss should stay as a tensor")

        self.auxiliary_loss.item = fail_item

    def forward(self, X):
        return (
            torch.zeros(X.size(0), self.num_classes, device=X.device),
            self.auxiliary_loss.to(X.device),
        )


class InvalidAuxiliaryClassifier(ClassifierExperiment):
    def __init__(self, auxiliary_loss: object) -> None:
        super().__init__(ModelConfig(input_dim=1, output_dim=2, learning_rate=1e-3))
        self.auxiliary_loss = auxiliary_loss

    def forward(self, X):
        return torch.zeros(X.size(0), self.num_classes), self.auxiliary_loss


class FakeTensorBoardExperiment:
    def __init__(self):
        self.images = []
        self.text = []

    def add_image(self, tag, image, global_step):
        self.images.append((tag, image, global_step))

    def add_text(self, tag, text_string, global_step):
        self.text.append((tag, text_string, global_step))


class FakeLogger:
    def __init__(self):
        self.experiment = FakeTensorBoardExperiment()


class TextOnlyExperiment:
    def __init__(self):
        self.text = []

    def add_text(self, tag, text_string, global_step):
        self.text.append((tag, text_string, global_step))


class TestClassifierMetricsLogger(unittest.TestCase):
    def test_empty_steps_do_not_pollute_metrics_or_log_fabricated_observations(self):
        model = LifecycleProbeClassifier()
        empty_batch = (torch.empty(0, 4), torch.empty(0, dtype=torch.long))
        model.trainer = SimpleNamespace(sanity_checking=True)
        for stage in ("training_step", "validation_step", "test_step"):
            with self.subTest(stage=stage):
                before = {
                    name: value.clone() for name, value in model.metrics.named_buffers()
                }
                loss = getattr(model, stage)(empty_batch, 0)
                self.assertTrue(torch.isfinite(loss))
                self.assertEqual(loss.item(), 0)
                loss.backward()
                torch.testing.assert_close(model.scale.grad, torch.tensor(0.0))
                model.zero_grad(set_to_none=True)
                self.assertEqual(model.log_calls, [])
                torch.testing.assert_close(dict(model.metrics.named_buffers()), before)
        # Subsequent real observations retain the ordinary cross-entropy mean.
        inputs, labels = torch.ones(2, 4), torch.tensor([0, 1])
        expected = nn.functional.cross_entropy(model(inputs), labels)
        torch.testing.assert_close(model.training_step((inputs, labels), 1), expected)
        self.assertEqual(model.metrics._train_count.item(), 2)

    @staticmethod
    def _step_output(
        total_loss: torch.Tensor,
        logits: torch.Tensor,
        labels: torch.Tensor,
    ) -> ClassifierStepOutput:
        return ClassifierStepOutput(total_loss, logits, labels)

    def test_step_output_is_a_frozen_named_record_of_current_step_facts(self) -> None:
        total_loss = torch.tensor(1.0, requires_grad=True)
        logits = torch.randn(2, 3, requires_grad=True)
        labels = torch.tensor([0, 2])

        output = ClassifierStepOutput(total_loss, logits, labels)

        self.assertEqual(
            tuple(field.name for field in fields(output)),
            ("total_loss", "logits", "labels"),
        )
        self.assertIs(output.total_loss, total_loss)
        self.assertIs(output.logits, logits)
        self.assertIs(output.labels, labels)
        with self.assertRaises(FrozenInstanceError):
            output.total_loss = torch.tensor(2.0)

    def test_private_metric_owners_preserve_registered_state_topology(self) -> None:
        logger = ClassifierMetricsLogger(num_classes=3)
        epoch_suffixes = (
            "loss_total",
            "correct",
            "count",
            "confidence_total",
            "confidence_count",
            "calibration_bin_confidence",
            "calibration_bin_correct",
            "calibration_bin_count",
            "confusion_matrix",
        )
        expected_buffers = tuple(
            f"_{stage}_{suffix}"
            for stage in ("train", "validation")
            for suffix in epoch_suffixes
        ) + (
            "_best_validation_accuracy",
            "_best_validation_loss",
            "_best_validation_accuracy_epoch",
            "_best_validation_loss_epoch",
        )

        self.assertIsInstance(logger._epoch_metrics_owner, _ClassifierEpochMetrics)
        self.assertIsInstance(logger._diagnostics_owner, _ClassifierDiagnostics)
        self.assertIsInstance(
            logger._validation_examples_owner,
            _ClassifierValidationExamples,
        )
        self.assertNotIsInstance(logger._epoch_metrics_owner, nn.Module)
        self.assertNotIsInstance(logger._diagnostics_owner, nn.Module)
        self.assertNotIsInstance(logger._validation_examples_owner, nn.Module)
        self.assertEqual(
            tuple(dict(logger.named_children())),
            (
                "train_accuracy",
                "train_f1_score",
                "validation_accuracy",
                "validation_f1_score",
                "test_accuracy",
                "test_f1_score",
            ),
        )
        self.assertEqual(tuple(dict(logger.named_buffers())), expected_buffers)
        self.assertEqual(logger._non_persistent_buffers_set, set(expected_buffers))
        self.assertEqual(tuple(logger.state_dict()), ())

    def test_epoch_owner_uses_current_buffers_after_dtype_conversion(self) -> None:
        logger = ClassifierMetricsLogger(num_classes=2).to(dtype=torch.float64)
        output = self._step_output(
            torch.tensor(0.5, dtype=torch.float64),
            torch.tensor([[4.0, 0.0], [0.0, 4.0]], dtype=torch.float64),
            torch.tensor([0, 1]),
        )

        logger.log_training_step(self._discard_log, output)

        state = logger._epoch_state("train")
        diagnostic_state = logger._diagnostic_state("train")
        self.assertIs(state.loss_total, logger._train_loss_total)
        self.assertIs(
            diagnostic_state.confusion_matrix,
            logger._train_confusion_matrix,
        )
        self.assertEqual(state.loss_total.dtype, torch.float64)
        self.assertEqual(diagnostic_state.confusion_matrix.dtype, torch.float64)
        metrics = logger.train_epoch_metrics()
        self.assertEqual(metrics["train/loss_epoch"].dtype, torch.float64)
        self.assertEqual(metrics["train/accuracy_epoch"].dtype, torch.float64)
        self.assertEqual(tuple(logger.state_dict()), ())

    def test_stage_steps_pass_the_owned_result_to_metrics_and_return_loss(self) -> None:
        model = HealthProbeClassifier()
        inputs = torch.ones(2, 1)
        labels = torch.tensor([0, 1])
        output = ClassifierStepOutput(
            total_loss=torch.tensor(0.5),
            logits=torch.zeros(2, 2),
            labels=labels,
        )

        for step_name, log_name in (
            ("training_step", "log_training_step"),
            ("validation_step", "log_validation_step"),
            ("test_step", "log_test_step"),
        ):
            with (
                self.subTest(step=step_name),
                patch.object(model, "_model_step", return_value=output),
                patch.object(model.metrics, log_name) as log_method,
            ):
                result = getattr(model, step_name)((inputs, labels), 0)

                self.assertIs(result, output.total_loss)
                self.assertIs(log_method.call_args.args[1], output)
                if step_name == "validation_step":
                    self.assertIs(log_method.call_args.args[2], inputs)

    def test_epoch_metrics_and_gap_are_sample_weighted(self):
        logger = ClassifierMetricsLogger(num_classes=2)

        logger.log_training_step(
            self._discard_log,
            self._step_output(
                torch.tensor(0.2),
                torch.tensor([[4.0, 0.0], [0.0, 4.0]]),
                torch.tensor([0, 1]),
            ),
        )
        logger.log_training_step(
            self._discard_log,
            self._step_output(
                torch.tensor(0.6),
                torch.tensor([[4.0, 0.0], [4.0, 0.0]]),
                torch.tensor([0, 1]),
            ),
        )
        logger.log_validation_step(
            self._discard_log,
            self._step_output(
                torch.tensor(0.7),
                torch.tensor([[4.0, 0.0], [4.0, 0.0]]),
                torch.tensor([0, 1]),
            ),
        )

        train_metrics = logger.train_epoch_metrics()
        validation_metrics = logger.validation_epoch_metrics()
        gap_metrics = logger.train_validation_gap_metrics()

        torch.testing.assert_close(
            train_metrics["train/loss_epoch"],
            torch.tensor(0.4),
        )
        torch.testing.assert_close(
            train_metrics["train/accuracy_epoch"],
            torch.tensor(0.75),
        )
        torch.testing.assert_close(
            validation_metrics["validation/loss_epoch"],
            torch.tensor(0.7),
        )
        torch.testing.assert_close(
            validation_metrics["validation/accuracy_epoch"],
            torch.tensor(0.5),
        )
        torch.testing.assert_close(gap_metrics["gap/accuracy"], torch.tensor(0.25))
        torch.testing.assert_close(gap_metrics["gap/loss"], torch.tensor(0.3))

    def test_gap_metrics_are_skipped_until_both_sides_exist(self):
        logger = ClassifierMetricsLogger(num_classes=2)

        logger.log_validation_step(
            self._discard_log,
            self._step_output(
                torch.tensor(0.7),
                torch.tensor([[4.0, 0.0], [4.0, 0.0]]),
                torch.tensor([0, 1]),
            ),
        )

        self.assertEqual(logger.train_validation_gap_metrics(), {})

    def test_epoch_resets_clear_gap_inputs(self):
        logger = ClassifierMetricsLogger(num_classes=2)

        logger.log_training_step(
            self._discard_log,
            self._step_output(
                torch.tensor(0.2),
                torch.tensor([[4.0, 0.0]]),
                torch.tensor([0]),
            ),
        )
        logger.log_validation_step(
            self._discard_log,
            self._step_output(
                torch.tensor(0.7),
                torch.tensor([[4.0, 0.0]]),
                torch.tensor([1]),
            ),
        )
        self.assertIn("gap/loss", logger.train_validation_gap_metrics())

        logger.reset_train_epoch()

        self.assertEqual(logger.train_epoch_metrics(), {})
        self.assertEqual(logger.train_validation_gap_metrics(), {})

    def test_epoch_logging_uses_expected_tags_and_lightning_options(self):
        logger = ClassifierMetricsLogger(num_classes=2)
        calls = []

        def log_fn(payload, **kwargs):
            calls.append((payload, kwargs))

        logger.log_training_step(
            self._discard_log,
            self._step_output(
                torch.tensor(0.2),
                torch.tensor([[4.0, 0.0], [0.0, 4.0]]),
                torch.tensor([0, 1]),
            ),
        )
        logger.log_validation_step(
            self._discard_log,
            self._step_output(
                torch.tensor(0.7),
                torch.tensor([[4.0, 0.0], [4.0, 0.0]]),
                torch.tensor([0, 1]),
            ),
        )

        logger.log_train_epoch(log_fn)
        logger.log_validation_epoch_and_gap(log_fn)

        self.assertEqual(
            calls[0][1],
            {"prog_bar": True, "on_step": False, "on_epoch": True},
        )
        self.assertIn("train/loss_epoch", calls[0][0])
        self.assertIn("train/accuracy_epoch", calls[0][0])
        self.assertEqual(
            calls[1][1],
            {"prog_bar": False, "on_step": False, "on_epoch": True},
        )
        self.assertIn("train/per_class/class_0/accuracy", calls[1][0])
        self.assertIn(
            "train/confusion_matrix/true_class_0/predicted_class_0/count",
            calls[1][0],
        )
        self.assertIn("train/confidence/mean", calls[1][0])
        self.assertEqual(
            calls[2][1],
            {"prog_bar": True, "on_step": False, "on_epoch": True},
        )
        self.assertIn("validation/loss_epoch", calls[2][0])
        self.assertIn("validation/accuracy_epoch", calls[2][0])
        self.assertIn("gap/loss", calls[2][0])
        self.assertIn("gap/accuracy", calls[2][0])
        self.assertEqual(
            calls[3][1],
            {"prog_bar": False, "on_step": False, "on_epoch": True},
        )
        self.assertIn("validation/per_class/class_0/accuracy", calls[3][0])
        self.assertIn(
            "validation/confusion_matrix/true_class_0/predicted_class_0/count",
            calls[3][0],
        )
        self.assertIn("validation/confidence/mean", calls[3][0])

    def test_per_class_confusion_and_confidence_metrics_are_reported(self):
        logger = ClassifierMetricsLogger(num_classes=4)
        probabilities = torch.tensor(
            [
                [0.90, 0.05, 0.03, 0.02],
                [0.10, 0.80, 0.05, 0.05],
                [0.10, 0.70, 0.10, 0.10],
                [0.05, 0.05, 0.85, 0.05],
                [0.60, 0.20, 0.10, 0.10],
            ]
        )
        logits = probabilities.log()
        targets = torch.tensor([0, 0, 1, 1, 2])

        logger.log_validation_step(
            self._discard_log,
            self._step_output(torch.tensor(0.5), logits, targets),
        )

        per_class = logger.validation_per_class_epoch_metrics()
        confusion = logger.validation_confusion_matrix_epoch_metrics()
        confidence = logger.validation_confidence_epoch_metrics()

        torch.testing.assert_close(
            per_class["validation/per_class/class_0/precision"],
            torch.tensor(0.5),
        )
        torch.testing.assert_close(
            per_class["validation/per_class/class_0/recall"],
            torch.tensor(0.5),
        )
        torch.testing.assert_close(
            per_class["validation/per_class/class_0/f1_score"],
            torch.tensor(0.5),
        )
        torch.testing.assert_close(
            per_class["validation/per_class/class_2/precision"],
            torch.tensor(0.0),
        )
        torch.testing.assert_close(
            per_class["validation/per_class/class_3/accuracy"],
            torch.tensor(0.0),
        )
        torch.testing.assert_close(
            confusion[
                "validation/confusion_matrix/true_class_0/predicted_class_1/count"
            ],
            torch.tensor(1.0),
        )
        torch.testing.assert_close(
            confusion[
                "validation/confusion_matrix/true_class_0/predicted_class_1/rate"
            ],
            torch.tensor(0.5),
        )
        torch.testing.assert_close(
            confusion[
                "validation/confusion_matrix/true_class_2/predicted_class_0/rate"
            ],
            torch.tensor(1.0),
        )
        torch.testing.assert_close(
            confidence["validation/confidence/mean"],
            torch.tensor(0.77),
        )
        torch.testing.assert_close(
            confidence["validation/calibration/ece"],
            torch.tensor(0.53),
        )

    def test_large_class_confusion_metrics_emit_bounded_top_pairs(self):
        logger = ClassifierMetricsLogger(
            num_classes=100,
            full_confusion_matrix_class_limit=20,
            top_confused_pair_limit=3,
        )
        logits = torch.full((6, 100), -8.0)
        targets = torch.tensor([0, 0, 1, 2, 3, 4])
        predictions = torch.tensor([1, 1, 2, 3, 4, 5])
        logits[torch.arange(targets.numel()), predictions] = 8.0

        logger.log_validation_step(
            self._discard_log,
            self._step_output(torch.tensor(0.5), logits, targets),
        )

        confusion = logger.validation_confusion_matrix_epoch_metrics()

        self.assertNotIn(
            "validation/confusion_matrix/true_class_0/predicted_class_1/count",
            confusion,
        )
        self.assertIn("validation/confusion_top_pairs/rank_1/count", confusion)
        self.assertIn("validation/confusion_top_pairs/rank_1/true_class", confusion)
        self.assertIn(
            "validation/confusion_top_pairs/rank_1/predicted_class",
            confusion,
        )
        self.assertLessEqual(len(confusion), 12)

    def test_empty_diagnostics_and_non_confused_large_matrices_emit_nothing(
        self,
    ) -> None:
        logger = ClassifierMetricsLogger(num_classes=2)

        self.assertEqual(logger.train_per_class_epoch_metrics(), {})
        self.assertEqual(logger.train_confusion_matrix_epoch_metrics(), {})
        self.assertEqual(logger.train_confidence_epoch_metrics(), {})

        no_pairs = ClassifierMetricsLogger(
            num_classes=21,
            full_confusion_matrix_class_limit=20,
            top_confused_pair_limit=3,
        )
        diagonal_logits = torch.full((2, 21), -8.0)
        diagonal_logits[0, 0] = 8.0
        diagonal_logits[1, 1] = 8.0
        no_pairs.log_validation_step(
            self._discard_log,
            self._step_output(
                torch.tensor(0.5),
                diagonal_logits,
                torch.tensor([0, 1]),
            ),
        )
        self.assertEqual(no_pairs.validation_confusion_matrix_epoch_metrics(), {})

        zero_limit = ClassifierMetricsLogger(
            num_classes=21,
            full_confusion_matrix_class_limit=20,
            top_confused_pair_limit=0,
        )
        confused_logits = diagonal_logits.clone()
        confused_logits[0].fill_(-8.0)
        confused_logits[0, 1] = 8.0
        zero_limit.log_validation_step(
            self._discard_log,
            self._step_output(
                torch.tensor(0.5),
                confused_logits,
                torch.tensor([0, 1]),
            ),
        )
        self.assertEqual(zero_limit.validation_confusion_matrix_epoch_metrics(), {})

    def test_defensive_top_pair_skips_zero_and_preserves_positive_payload(
        self,
    ) -> None:
        diagnostics = _ClassifierDiagnostics(
            num_classes=2,
            confidence_bin_count=10,
            full_confusion_matrix_class_limit=20,
            top_confused_pair_limit=3,
        )
        confusion_matrix = torch.zeros((2, 2), dtype=torch.float64)
        rate_matrix = torch.tensor(
            [[0.0, 0.25], [0.75, 0.0]],
            dtype=torch.float64,
        )

        payload = diagnostics._top_confused_pair_payload(
            "validation",
            confusion_matrix,
            rate_matrix,
            values=torch.tensor([0.0, 1.0], dtype=torch.float64),
            flat_indices=torch.tensor([1, 2]),
        )

        pair_prefix = "validation/confusion_top_pairs/rank_2"
        self.assertEqual(
            set(payload),
            {
                f"{pair_prefix}/count",
                f"{pair_prefix}/rate",
                f"{pair_prefix}/true_class",
                f"{pair_prefix}/predicted_class",
            },
        )
        torch.testing.assert_close(
            payload[f"{pair_prefix}/count"],
            torch.tensor(1.0, dtype=torch.float64),
        )
        torch.testing.assert_close(payload[f"{pair_prefix}/rate"], rate_matrix[1, 0])
        torch.testing.assert_close(
            payload[f"{pair_prefix}/true_class"],
            torch.tensor(1.0, dtype=torch.float64),
        )
        torch.testing.assert_close(
            payload[f"{pair_prefix}/predicted_class"],
            torch.tensor(0.0, dtype=torch.float64),
        )

        with self.assertRaises(ValueError):
            diagnostics._top_confused_pair_payload(
                "validation",
                confusion_matrix,
                rate_matrix,
                values=torch.tensor([1.0]),
                flat_indices=torch.tensor([], dtype=torch.long),
            )

    def test_best_validation_tracks_best_accuracy_and_loss_epochs(self):
        logger = ClassifierMetricsLogger(num_classes=2)

        logger.log_validation_step(
            self._discard_log,
            self._step_output(
                torch.tensor(0.8),
                torch.tensor([[4.0, 0.0], [0.0, 4.0]]),
                torch.tensor([0, 1]),
            ),
        )
        first_best = logger.update_best_validation_metrics(epoch=3)
        logger.reset_validation_epoch()
        logger.log_validation_step(
            self._discard_log,
            self._step_output(
                torch.tensor(0.4),
                torch.tensor([[4.0, 0.0], [4.0, 0.0]]),
                torch.tensor([0, 1]),
            ),
        )
        second_best = logger.update_best_validation_metrics(epoch=4)

        torch.testing.assert_close(
            first_best["best_validation/accuracy"],
            torch.tensor(1.0),
        )
        torch.testing.assert_close(
            second_best["best_validation/accuracy"],
            torch.tensor(1.0),
        )
        torch.testing.assert_close(
            second_best["best_validation/loss"],
            torch.tensor(0.4),
        )
        torch.testing.assert_close(
            second_best["best_validation/epoch"],
            torch.tensor(3.0),
        )
        torch.testing.assert_close(
            second_best["best_validation/loss_epoch"],
            torch.tensor(4.0),
        )

    def test_empty_and_tied_validation_epochs_preserve_best_state(self) -> None:
        logger = ClassifierMetricsLogger(num_classes=2)
        calls = []

        self.assertEqual(logger.update_best_validation_metrics(epoch=1), {})
        logger.log_best_validation(
            lambda payload, **kwargs: calls.append((payload, kwargs)),
            epoch=1,
        )
        self.assertEqual(calls, [])

        tied_output = self._step_output(
            torch.tensor(0.5),
            torch.tensor([[4.0, 0.0], [0.0, 4.0]]),
            torch.tensor([0, 1]),
        )
        logger.log_validation_step(self._discard_log, tied_output)
        logger.update_best_validation_metrics(epoch=2)
        logger.reset_validation_epoch()
        logger.log_validation_step(self._discard_log, tied_output)

        tied_best = logger.update_best_validation_metrics(epoch=9)

        torch.testing.assert_close(
            tied_best["best_validation/accuracy"],
            torch.tensor(1.0),
        )
        torch.testing.assert_close(
            tied_best["best_validation/loss"],
            torch.tensor(0.5),
        )
        torch.testing.assert_close(
            tied_best["best_validation/accuracy_epoch"],
            torch.tensor(2.0),
        )
        torch.testing.assert_close(
            tied_best["best_validation/loss_epoch"],
            torch.tensor(2.0),
        )

    def test_validation_examples_log_most_confident_wrong_images_and_labels(self):
        logger = ClassifierMetricsLogger(num_classes=2, validation_example_limit=2)
        tensorboard_logger = FakeLogger()
        examples = torch.arange(12, dtype=torch.float32).reshape(3, 1, 2, 2)
        logits = torch.tensor(
            [
                [0.90, 0.10],
                [0.05, 0.95],
                [0.30, 0.70],
            ]
        ).log()
        targets = torch.tensor([0, 0, 0])

        logger.log_validation_step(
            self._discard_log,
            self._step_output(torch.tensor(0.5), logits, targets),
            examples,
        )
        logger.log_validation_examples(tensorboard_logger, epoch=7)

        image_tag, image, image_step = tensorboard_logger.experiment.images[0]
        text_tag, text, text_step = tensorboard_logger.experiment.text[0]

        self.assertEqual(image_tag, "validation/examples/most_confident_wrong")
        self.assertEqual(image_step, 7)
        self.assertEqual(image.shape, torch.Size([3, 2, 4]))
        self.assertEqual(
            text_tag,
            "validation/examples/most_confident_wrong_labels",
        )
        self.assertEqual(text_step, 7)
        self.assertIn("true=0 predicted=1 confidence=0.9500", text)
        self.assertIn("true=0 predicted=1 confidence=0.7000", text)

    def test_validation_example_lifecycle_handles_partial_or_absent_loggers(self):
        logger = ClassifierMetricsLogger(num_classes=2, validation_example_limit=1)
        examples = torch.arange(8, dtype=torch.float32).reshape(2, 1, 2, 2)
        output = self._step_output(
            torch.tensor(0.5),
            torch.tensor([[0.1, 0.9], [0.2, 0.8]]),
            torch.tensor([0, 0]),
        )
        logger.log_validation_step(self._discard_log, output, examples)

        logger.log_validation_examples(None, epoch=4)
        text_only_experiment = TextOnlyExperiment()
        text_only_logger = type(
            "TextOnlyLogger",
            (),
            {"experiment": text_only_experiment},
        )()
        logger.log_validation_examples(text_only_logger, epoch=4)

        self.assertEqual(len(text_only_experiment.text), 1)
        self.assertIn("true=0 predicted=1", text_only_experiment.text[0][1])

        logger.reset_validation_epoch()
        logger.log_validation_examples(text_only_logger, epoch=5)
        self.assertEqual(len(text_only_experiment.text), 1)

    def test_validation_example_boundaries_cover_invalid_channels_empty_and_rgb(
        self,
    ) -> None:
        owner = _ClassifierValidationExamples(limit=2)
        logits = torch.tensor([[0.0, 4.0]])
        labels = torch.tensor([0])

        owner.update(torch.ones(1, 2, 2, 2), logits, labels)
        self.assertEqual(owner._examples, [])
        self.assertIsNone(owner._grid())

        rgb_examples = torch.arange(12, dtype=torch.float32).reshape(1, 3, 2, 2)
        owner.update(rgb_examples, logits, labels)
        grid = owner._grid()

        self.assertIsNotNone(grid)
        self.assertEqual(grid.shape, torch.Size([3, 2, 2]))

        image_only_experiment = type(
            "ImageOnlyExperiment",
            (),
            {"add_image": lambda self, tag, image, global_step: None},
        )()
        image_only_logger = SimpleNamespace(experiment=image_only_experiment)
        owner.emit(image_only_logger, epoch=3)

    def test_empty_epoch_loggers_never_emit_empty_payloads(self) -> None:
        logger = ClassifierMetricsLogger(num_classes=2)
        calls = []

        def log_fn(payload, **kwargs):
            calls.append((payload, kwargs))

        logger.log_train_epoch(log_fn)
        logger.log_validation_epoch_and_gap(log_fn)

        self.assertEqual(calls, [])

    def test_real_steps_epoch_hooks_sanity_boundary_and_optimizer_health(self) -> None:
        model = LifecycleProbeClassifier()
        external_logger = FakeLogger()
        model._trainer = SimpleNamespace(
            sanity_checking=True,
            current_epoch=3,
            logger=external_logger,
        )
        images = torch.arange(8, dtype=torch.float32).reshape(2, 1, 2, 2)
        labels = torch.tensor([0, 1])
        expected_loss = nn.functional.cross_entropy(model.fixed_logits, labels)

        model.metrics.update_train_epoch(
            torch.tensor(9.0),
            model.fixed_logits,
            labels,
        )
        model.on_train_epoch_start()
        self.assertEqual(model.metrics.train_epoch_metrics(), {})
        train_loss = model.training_step((images, labels), 0)
        model.on_train_epoch_end()

        torch.testing.assert_close(train_loss, expected_loss)
        self.assertIs(model.forward_calls[0], images)
        self.assertTrue(any("train/loss" in payload for payload, _ in model.log_calls))
        self.assertTrue(
            any("train/loss_epoch" in payload for payload, _ in model.log_calls)
        )

        model.on_validation_epoch_start()
        sanity_loss = model.validation_step((images, labels), 0)
        model.on_validation_epoch_end()

        torch.testing.assert_close(sanity_loss, expected_loss)
        self.assertEqual(external_logger.experiment.images, [])
        self.assertFalse(
            any("best_validation/accuracy" in payload for payload, _ in model.log_calls)
        )

        model._trainer.sanity_checking = False
        model.on_validation_epoch_start()
        validation_loss = model.validation_step((images, labels), 0)
        model.on_validation_epoch_end()
        test_loss = model.test_step((images, labels), 0)

        torch.testing.assert_close(validation_loss, expected_loss)
        torch.testing.assert_close(test_loss, expected_loss)
        self.assertTrue(
            any("validation/loss" in payload for payload, _ in model.log_calls)
        )
        self.assertTrue(any("test/loss" in payload for payload, _ in model.log_calls))
        self.assertTrue(
            any("best_validation/accuracy" in payload for payload, _ in model.log_calls)
        )
        self.assertEqual(len(external_logger.experiment.images), 1)
        torch.testing.assert_close(
            model.metrics._validation_examples_owner._examples[0].image,
            images[1],
        )

        train_loss.backward()
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        model.on_before_optimizer_step(optimizer)
        health_payload, health_kwargs = model.log_calls[-1]
        self.assertEqual(
            set(health_payload),
            {
                "gradients/global_norm",
                "parameters/global_norm",
                "updates/update_to_weight_ratio",
                "gradients/nan_count",
                "gradients/inf_count",
            },
        )
        self.assertEqual(
            health_kwargs,
            {"prog_bar": False, "on_step": True, "on_epoch": False},
        )

        empty_health_model = EmptyHealthProbeClassifier()
        empty_health_model.on_before_optimizer_step(
            torch.optim.SGD(empty_health_model.parameters(), lr=0.1)
        )
        self.assertEqual(empty_health_model.log_calls, [])

    def test_optimizer_health_does_not_square_large_finite_gradients_in_fp32(self):
        model = HealthProbeClassifier()
        model.probe.grad = torch.tensor([3e30, -4e30])
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        metrics = model.optimizer_health_metrics(optimizer)
        torch.testing.assert_close(metrics["gradients/global_norm"], torch.tensor(5e30))
        torch.testing.assert_close(
            metrics["updates/update_to_weight_ratio"], torch.tensor(1e29)
        )
        self.assertEqual(metrics["gradients/inf_count"].item(), 0)

    def test_optimizer_health_metrics_report_norm_ratio_and_bad_gradient_counts(self):
        model = HealthProbeClassifier()
        model.probe.grad = torch.tensor([6.0, 8.0])
        model.bad_probe.grad = torch.tensor([float("nan"), float("inf")])
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)

        metrics = model.optimizer_health_metrics(optimizer)

        torch.testing.assert_close(
            metrics["parameters/global_norm"],
            torch.tensor(5.0),
        )
        torch.testing.assert_close(
            metrics["gradients/global_norm"],
            torch.tensor(10.0),
        )
        torch.testing.assert_close(
            metrics["updates/update_to_weight_ratio"],
            torch.tensor(0.2),
        )
        torch.testing.assert_close(
            metrics["gradients/nan_count"],
            torch.tensor(1.0),
        )
        torch.testing.assert_close(
            metrics["gradients/inf_count"],
            torch.tensor(1.0),
        )

        optimizer.param_groups[0]["params"].append(None)
        model.probe.grad = None
        metrics_without_gradient = model.optimizer_health_metrics(optimizer)
        self.assertTrue(
            torch.isfinite(metrics_without_gradient["parameters/global_norm"])
        )

    def test_model_step_adds_auxiliary_loss_without_scalar_sync(self):
        model = AuxiliaryLossProbeClassifier()
        output = model._model_step(
            (
                torch.ones(2, 1),
                torch.tensor([0, 1]),
            )
        )

        torch.testing.assert_close(
            output.total_loss,
            torch.tensor(0.9431471824645996),
        )
        torch.testing.assert_close(output.logits, torch.zeros(2, 2))
        torch.testing.assert_close(output.labels, torch.tensor([0, 1]))

    def test_model_step_rejects_non_scalar_or_non_tensor_auxiliary_loss(self):
        batch = torch.ones(2, 1), torch.tensor([0, 1])
        for auxiliary_loss in (torch.ones(2), 0.5):
            with self.subTest(auxiliary_loss=auxiliary_loss):
                model = InvalidAuxiliaryClassifier(auxiliary_loss)
                with self.assertRaisesRegex(ValueError, "auxiliary loss"):
                    model._model_step(batch)

    def test_invalid_model_output_contract_is_rejected_at_the_classifier_seam(
        self,
    ) -> None:
        model = HealthProbeClassifier()
        inputs = torch.ones(2, 1)
        labels = torch.tensor([0, 1])
        logits = torch.zeros(2, 2)
        invalid_outputs = (
            ((logits,), "two-item tuple"),
            ((logits, torch.tensor(0.0), torch.tensor(0.0)), "two-item tuple"),
            ("not logits", "rank-2 tensor"),
            ((logits.unsqueeze(0), torch.ones(2)), "rank-2 tensor"),
            (logits[:1], "batch dimension"),
            (torch.zeros(2, 3), "class dimension"),
        )

        for output, message in invalid_outputs:
            with (
                self.subTest(message=message),
                patch.object(model, "forward", return_value=output),
                patch.object(
                    model.loss_fn,
                    "forward",
                    wraps=model.loss_fn.forward,
                ) as loss,
                self.assertRaisesRegex(ValueError, message),
            ):
                model._model_step((inputs, labels))
            loss.assert_not_called()

    def test_invalid_classifier_batch_geometry_is_rejected_before_forward(self) -> None:
        model = HealthProbeClassifier()
        inputs = torch.ones(2, 1)
        labels = torch.tensor([0, 1])
        invalid_batches = (
            ((inputs,), "must contain"),
            (("not inputs", labels), "input must be a tensor"),
            ((inputs, labels.unsqueeze(1)), "rank-1 tensor"),
            ((inputs[:1], labels), "batch dimension"),
        )

        for batch, message in invalid_batches:
            with (
                self.subTest(message=message),
                patch.object(model, "forward", wraps=model.forward) as forward,
                self.assertRaisesRegex(ValueError, message),
            ):
                model._model_step(batch)
            forward.assert_not_called()

    def _discard_log(self, payload, **kwargs):
        pass


if __name__ == "__main__":
    unittest.main()
