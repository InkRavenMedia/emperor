from __future__ import annotations

import json
import tempfile
import unittest
import uuid
from pathlib import Path

from emperor_workbench.api import create_app
from emperor_workbench.settings import WorkbenchApiSettings
from tests.support import lifespan_client


class RecurrentReasoningSnapshotTests(unittest.IsolatedAsyncioTestCase):
    async def test_saved_reasoning_template_rebuilds_the_same_graph(self) -> None:
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        settings = WorkbenchApiSettings(
            state_root=str(root / "state"),
            snapshots_root=str(root / "snapshots"),
            logs_root=str(root / "logs"),
            auth_mode="none",
            allow_unsafe_local_mutations=True,
        )
        model = {"modelType": "linears", "model": "linear"}
        target = {**model, "preset": "baseline"}
        template = {
            "type": "LatentTreeRecurrentConfig",
            "discount": 0.0,
            "tree_depth": 2,
            "normalize_latents_flag": False,
            "value_config": {
                "type": "RecurrentProjectionModelConfig",
                "model_option": "ADAPTIVE_LINEAR_STACK",
                "generator_hidden_dim": 12,
                "stack_num_layers": 2,
            },
        }
        overrides = {
            "RECURRENT_FLAG": "true",
            "RECURRENT_COMPOSITION_OPTION": template["type"],
            "RECURRENT_VARIANT_CONFIG": json.dumps(template),
            "HIDDEN_DIM": "32",
        }
        async with lifespan_client(create_app(settings)) as client:
            response = await client.get(
                "/models/linears/linear/config-schema", params={"preset": "baseline"}
            )
            self.assertEqual(response.status_code, 200)
            fields = {
                entry["key"].upper(): entry for entry in response.json()["fields"]
            }
            choice = fields["RECURRENT_COMPOSITION_OPTION"]
            self.assertIn(template["type"], choice["choices"])
            self.assertNotIn("AppendOnlyThoughtRecurrentConfig", choice["choices"])
            variant = fields["RECURRENT_VARIANT_CONFIG"]
            self.assertEqual(variant["type"], "json")
            self.assertTrue(variant["nullable"])
            self.assertIn("block_config", variant["description"])
            saved = await client.post(
                "/config-snapshots",
                json={
                    **target,
                    "name": "Tree with adaptive values",
                    "overrides": overrides,
                },
                headers={
                    "X-Workbench-Mutation": "true",
                    "Idempotency-Key": uuid.uuid4().hex,
                },
            )
            self.assertEqual(saved.status_code, 200, saved.text)
            identifier = saved.json()["id"]

        async with lifespan_client(create_app(settings)) as client:
            listed = await client.get("/config-snapshots", params=model)
            self.assertEqual(listed.status_code, 200, listed.text)
            (record,) = listed.json()["snapshots"]
            self.assertEqual(record["id"], identifier)
            stored = record["overrides"]
            encoded = json.loads(stored["RECURRENT_VARIANT_CONFIG"])
            self.assertEqual(encoded["discount"], 0.0)
            self.assertNotIn("action_count", encoded)
            self.assertEqual(encoded["tree_depth"], 2)
            self.assertIs(encoded["normalize_latents_flag"], False)
            self.assertEqual(encoded["value_config"]["generator_hidden_dim"], 12)
            body = {**target, "dataset": "Mnist"}
            before = await client.post(
                "/inspect", json={**body, "overrides": overrides}
            )
            after = await client.post("/inspect", json={**body, "overrides": stored})
            self.assertEqual(before.status_code, 200, before.text)
            self.assertEqual(after.status_code, 200, after.text)
            self.assertEqual(before.json(), after.json())
            nodes = after.json()["nodes"]
            tree = next(
                node for node in nodes if node["typeName"] == "LatentTreeRecurrent"
            )
            self.assertEqual(tree["config"]["typeName"], template["type"])
            self.assertTrue(tree["description"])
            self.assertTrue(any("Adaptive" in n["typeName"] for n in nodes))
            mismatch = await client.post(
                "/inspect",
                json={
                    **body,
                    "overrides": {
                        **stored,
                        "RECURRENT_COMPOSITION_OPTION": "FixedPointRecurrentConfig",
                    },
                },
            )
            self.assertEqual(mismatch.status_code, 400, mismatch.text)
            self.assertIn("recurrent_variant_config", mismatch.json()["detail"].lower())
