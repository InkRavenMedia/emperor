from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from model_runtime.inspection import GraphEdge, GraphNode
from models.inspection_cli import _print_tree

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
SOURCE_ROOT = REPOSITORY_ROOT / "src"


class TestSourceModelShapeInspectionCli(unittest.TestCase):
    def test_text_tree_expands_shared_dag_nodes_only_once(self) -> None:
        layer_count = 17

        def node(node_id: str, type_name: str) -> GraphNode:
            return GraphNode(
                id=node_id,
                type_name=type_name,
                path=node_id,
                description=None,
                graph_role="architecture",
                parameter_count=0,
                parameter_size_bytes=0,
                details={},
                configuration=None,
            )

        nodes = [node("root", "Root")]
        edges: list[GraphEdge] = []
        previous_ids = ["root"]
        for layer_index in range(layer_count):
            layer_ids = [f"layer_{layer_index}_{side}" for side in ("left", "right")]
            nodes.extend(node(node_id, "Shared") for node_id in layer_ids)
            edges.extend(
                GraphEdge(f"{parent_id}-{child_id}", parent_id, child_id)
                for parent_id in previous_ids
                for child_id in layer_ids
            )
            previous_ids = layer_ids

        with patch("builtins.print") as output:
            _print_tree(nodes, edges)

        rendered_lines = [str(call.args[0]) for call in output.call_args_list]
        self.assertEqual(len(rendered_lines), len(edges) + 1)
        self.assertTrue(any("[reference]" in line for line in rendered_lines))

    def test_print_model_shapes_annotates_the_model_tree(self) -> None:
        environment = os.environ.copy()
        with tempfile.TemporaryDirectory() as matplotlib_config_dir:
            environment["MPLCONFIGDIR"] = matplotlib_config_dir
            completed = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "models.project_cli",
                    "--model-type",
                    "linears",
                    "--model",
                    "linear",
                    "--preset",
                    "baseline",
                    "--datasets",
                    "mnist",
                    "--print-model-shapes",
                ],
                cwd=SOURCE_ROOT,
                env=environment,
                capture_output=True,
                text=True,
                check=False,
            )

        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertEqual(completed.stderr, "")
        self.assertIn(
            "shape sample: dataset=Mnist, task=image-classification, "
            "batch=1, mode=eval/no_grad",
            completed.stdout,
        )
        self.assertIn(
            "model: Model {in: X=float32[1,1,28,28] -> out: output=float32[1,10]}",
            completed.stdout,
        )
        self.assertIn("loss_fn: CrossEntropyLoss {not called}", completed.stdout)


if __name__ == "__main__":
    unittest.main()


def test_inspection_forms_reject_irrelevant_run_controls(capsys):
    from models.project_cli import main

    selectors = ["--model-type", "linears", "--model", "linear"]
    for controls in (
        ["--all-presets"],
        ["--presets", "baseline", "weighted-residual"],
        ["--preset", "baseline", "--datasets", "mnist", "fashion-mnist"],
        ["--preset", "baseline", "--datasets", "mnist", "--datasets", "fashion-mnist"],
        ["--preset", "baseline", "--dataset", "mnist"],
        ["--preset", "baseline", "--preset", "weighted-residual"],
        ["--preset", "baseline", "--resume-checkpoint", "absent.ckpt"],
        ["--preset", "baseline", "--grid-search"],
        ["--preset", "baseline", "--monitors", "linear"],
    ):
        for start, end in ((["inspect"], []), ([], ["--print-model"])):
            try:
                status = main([*start, *selectors, *controls, *end])
            except SystemExit as error:
                status = error.code
            assert status != 0, (start, controls)
            captured = capsys.readouterr()
            assert "Traceback" not in captured.err


def test_both_inspection_forms_describe_the_same_single_dataset(capsys):
    import json

    from models.project_cli import main

    arguments = [
        "--model-type",
        "linears",
        "--model",
        "linear",
        "--preset",
        "baseline",
        "--datasets",
        "mnist",
        "--format",
        "json",
    ]
    assert main(["inspect", *arguments]) == 0
    direct = json.loads(capsys.readouterr().out)
    assert main([*arguments, "--print-model"]) == 0
    assert json.loads(capsys.readouterr().out) == direct
