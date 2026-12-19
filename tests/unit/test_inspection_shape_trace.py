from __future__ import annotations

import os
import unittest
from unittest.mock import patch

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

from model_runtime.inspection import InspectionRequest, inspect_model_shapes
from models.catalog import model_package


class InspectionShapeTraceTests(unittest.TestCase):
    def test_shape_trace_executes_a_synthetic_input_for_every_experiment_task(
        self,
    ) -> None:
        cases = (
            ("linears/linear", ((1, 1, 28, 28),)),
            ("vit/linear", ((1, 1, 28, 28),)),
            ("mlp_mixer/linear", ((1, 1, 28, 28),)),
            ("bert/linear", ((1, 35),)),
            ("gpt/linear", ((1, 35),)),
            ("transformer/linear", ((1, 64), (1, 63))),
        )

        for model_id, expected_inputs in cases:
            with self.subTest(model=model_id):
                package = model_package(model_id)
                self.assertIsNotNone(package)
                assert package is not None

                result, trace = inspect_model_shapes(
                    package,
                    InspectionRequest(preset="baseline"),
                )

                self.assertEqual(result.identity, package.identity)
                self.assertEqual(
                    tuple(tensor.shape for tensor in trace.sample_inputs),
                    expected_inputs,
                )
                self.assertEqual(trace.batch_size, 1)
                self.assertEqual(trace.modules[0].node_id, "__root__")
                self.assertEqual(len(trace.modules[0].calls), 1)
                self.assertTrue(trace.modules[0].calls[0].outputs)
                self.assertEqual(trace.methods, ())

    def test_variable_trace_records_same_shape_reassignments_and_source_locations(
        self,
    ) -> None:
        package = model_package("linears/linear")
        assert package is not None

        with patch(
            "model_runtime.inspection.shape_trace._package_distributions",
            return_value={},
        ):
            _result, trace = inspect_model_shapes(
                package,
                InspectionRequest(
                    preset="baseline",
                    overrides={"stack_num_layers": 1},
                ),
                detail="variables",
            )

        model_forward = next(
            method
            for method in trace.methods
            if method.parent_id is None
            and method.qualified_name == "ThreeStageClassifier.forward"
        )
        self.assertEqual(model_forward.module_path, "model")
        self.assertEqual(model_forward.source_path, "models/_classifier_stages.py")
        features_forward = next(
            method
            for method in trace.methods
            if method.qualified_name == "ThreeStageFeatures.forward"
        )
        self.assertEqual(features_forward.source_path, "models/_classifier_stages.py")
        self.assertEqual(model_forward.inputs[0].shape, (1, 1, 28, 28))
        model_variables = {
            (tensor.name, tensor.shape)
            for method in (model_forward, features_forward)
            for variable in method.variables
            for tensor in variable.tensors
        }
        self.assertIn(("inputs", (1, 784)), model_variables)
        self.assertIn(("main_state.hidden", (1, 32)), model_variables)
        self.assertIn(("output_state.hidden", (1, 10)), model_variables)

        layer_pipeline = next(
            method
            for method in trace.methods
            if method.qualified_name == "LayerProcessingPipeline.process_normal_layer"
            and method.module_path == "main_model.layers.0.pipeline"
        )
        self.assertEqual(layer_pipeline.source_path, "emperor/layers/_pipeline/core.py")
        same_shape_state_assignments = [
            tensor
            for variable in layer_pipeline.variables
            for tensor in variable.tensors
            if tensor.name == "state.hidden" and tensor.shape == (1, 32)
        ]
        self.assertGreaterEqual(len(same_shape_state_assignments), 2)
        self.assertTrue(
            all(
                method.source_path.startswith(("models/", "emperor/"))
                for method in trace.methods
            )
        )

    def test_recurrent_modules_report_each_execution(self) -> None:
        package = model_package("linears/linear")
        assert package is not None

        _result, trace = inspect_model_shapes(
            package,
            InspectionRequest(preset="recurrent"),
        )
        modules = {module.node_id: module for module in trace.modules}
        expected_initial_iterations = 2

        self.assertEqual(
            len(modules["main_model.step"].calls), expected_initial_iterations
        )
        self.assertEqual(
            len(modules["main_model.step.block_model"].calls),
            expected_initial_iterations,
        )
        self.assertEqual(
            len(modules["main_model.step.block_model.layers.0"].calls),
            expected_initial_iterations,
        )


if __name__ == "__main__":
    unittest.main()
