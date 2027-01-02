"""Ownership, restore and diagnostics for the learned-route ACT predictors."""

import gc
import pickle
import tempfile
import unittest
from dataclasses import replace
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import torch

from emperor.halting import (
    AdaptiveComputationTime,
    AdaptiveComputationTimeConfig,
    HaltingHiddenStateModeOptions,
    HaltingMonitorCallback,
    RavenConfig,
    ReferenceRun,
)
from emperor.neuron import (
    NeuronClusterConfig,
    NeuronClusterMonitorCallback,
    NeuronClusterOptimizerSyncCallback,
    NeuronHaltingGranularityOptions,
    NeuronHaltingOwnerOptions,
    NeuronRegionConfig,
    NeuronSequenceRoutingOptions,
    NucleusConfig,
    TerminalRoutingTreeConfig,
    TerminalRoutingTreeDepthOptions,
)
from emperor.neuron._cluster.routing.state import NeuronClusterForwardContext
from emperor.sampler import CentroidRouterConfig
from emperor.transformer import TransformerEncoderLayerState
from emperor.transformer.sequence_expansion import ExpansionOwner, ExpansionPolicy
from unit.test_neuron import NeuronTestCase, ScriptedSampler
from unit.test_neuron_cluster_monitor import FakeLightningModule
from unit.test_sequence_expansion import expansion_config
from unit.test_transformer import encoder_stack


class _Increment(torch.nn.Module):
    def forward(self, state):
        return replace(state, hidden=state.hidden + 1)


def _distributed_winner(rank: int, rendezvous: str, cfg: NeuronClusterConfig):
    torch.distributed.init_process_group(
        backend="gloo",
        init_method=f"file://{rendezvous}",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=30),
    )
    try:
        cluster = cfg.build()
        cluster.entry_sampler = ScriptedSampler([0, 1], [0.75, 0.25])
        for x, site in enumerate(cluster.cluster.values(), start=1):
            site.nucleus.model = _Increment()
            connection = site.terminal.neuron_connections.tolist().index([x, 1, 1])
            site.terminal.sampler = ScriptedSampler([connection], [1.0])
            with torch.no_grad():
                for parameter in site.route_halting_model.parameters():
                    parameter.zero_()
        distributed = torch.nn.parallel.DistributedDataParallel(
            cluster.eval(), find_unused_parameters=True, broadcast_buffers=False
        )
        for iteration in range(2):
            # Each worker scores only one gate and swaps winners on the next pass.
            weights = [0.25, 0.75] if rank == iteration else [0.75, 0.25]
            cluster.entry_sampler.probabilities.copy_(torch.tensor(weights))
            distributed.zero_grad(set_to_none=True)
            output = distributed(
                TransformerEncoderLayerState(
                    hidden=torch.ones(1, 1, 4, requires_grad=True)
                )
            )
            output.hidden[0, 0, 0].backward()
            for site in cluster.cluster.values():
                gate = site.route_halting_model.halting_gate_model
                bias = gate.layers[0].model.bias_params
                # Local derivative = (2 - 3) * sigmoid'(0). Only one worker contributes.
                torch.testing.assert_close(bias.grad, torch.full_like(bias, -0.125))
        del distributed, output, cluster, site, gate, bias, parameter
        gc.collect()
        torch.distributed.barrier()
    finally:
        torch.distributed.destroy_process_group()


class TestWinnerLifecycle(NeuronTestCase):
    def configuration(self, **changes) -> NeuronClusterConfig:
        gate = AdaptiveComputationTimeConfig(
            threshold=0.999,
            min_steps=1,
            hidden_state_mode=HaltingHiddenStateModeOptions.RAW,
            ponder_cost_weight=0.0,
            halting_gate_config=self.router_config(self.input_dim, 1).model_config,
        )
        return replace(
            NeuronClusterConfig(
                x_axis_total_neurons=3,
                y_axis_total_neurons=1,
                z_axis_total_neurons=1,
                initial_x_axis_total_neurons=2,
                max_steps=1,
                sequence_routing_mode=NeuronSequenceRoutingOptions.LEARNED,
                neuron_config=self.neuron_config(),
                halting_config=gate,
                halting_owner=NeuronHaltingOwnerOptions.WINNING_NEURON,
            ),
            **changes,
        )

    def test_only_occupied_sites_own_distinct_route_act(self):
        cfg = self.configuration()
        cluster = cfg.build()
        self.assertIsNone(cluster.halting_model)
        self.assertNotIn("halting_model", cluster._modules)
        first, second = (site.route_halting_model for site in cluster.cluster.values())
        self.assertIsInstance(first, AdaptiveComputationTime)
        self.assertIsInstance(second, AdaptiveComputationTime)
        self.assertEqual(first.input_dim, self.input_dim)
        self.assertIsNone(cfg.halting_config.input_dim)
        self.assertTrue(set(first.parameters()).isdisjoint(second.parameters()))
        gate_keys = [
            key for key in cluster.state_dict() if "halting_gate_model." in key
        ]
        self.assertEqual(
            gate_keys,
            [
                f"cluster.neuron_{x}_1_1.route_halting_model.halting_gate_model."
                f"layers.0.model.{field}_params"
                for x in (1, 2)
                for field in ("weight", "bias")
            ],
        )
        # A caller editing the original template cannot retarget later births.
        cfg.halting_config.threshold = 0.1
        self.assertEqual(
            cluster.initialize_neuron(3, 1, 1).route_halting_model.threshold, 0.999
        )

    def test_explicit_cluster_owner_is_legacy_including_rng_and_keys(self):
        legacy = self.configuration(halting_owner=None)
        explicit = replace(legacy, halting_owner=NeuronHaltingOwnerOptions.CLUSTER)
        with torch.random.fork_rng():
            torch.manual_seed(130)
            source = legacy.build()
            after = torch.get_rng_state()
            torch.manual_seed(130)
            target = explicit.build()
            torch.testing.assert_close(torch.get_rng_state(), after)
        self.assertIs(source.halting_owner, NeuronHaltingOwnerOptions.CLUSTER)
        self.assertIsInstance(source.halting_model, AdaptiveComputationTime)
        self.assertTrue(
            all(site.route_halting_model is None for site in source.cluster.values())
        )
        self.assertIn(
            "halting_model.halting_gate_model.layers.0.model.weight_params",
            source.state_dict(),
        )
        torch.testing.assert_close(target.state_dict(), source.state_dict())
        target.load_state_dict(source.state_dict(), strict=True)

    def test_invalid_owner_and_unsupported_combinations_fail_before_rng(self):
        cfg = self.configuration()
        act = cfg.halting_config
        terminal = cfg.neuron_config.terminal_config
        signed = self.sampler_config(
            router_config=CentroidRouterConfig(
                input_dim=self.input_dim,
                num_experts=self.terminal_total_connections(),
                noisy_topk_flag=False,
            )
        )
        tree = TerminalRoutingTreeConfig(
            depth=TerminalRoutingTreeDepthOptions.TWO,
            direction_branch_counts=(4,),
            direction_top_k=(2,),
        )
        for field, value, message in (
            ("halting_owner", "WINNING_NEURON", "halting_owner"),
            ("halting_owner", False, "halting_owner"),
            ("sequence_routing_mode", None, "LEARNED"),
            (
                "sequence_routing_mode",
                NeuronSequenceRoutingOptions.SEQUENTIAL,
                "LEARNED",
            ),
            ("beam_width", 2, "beam_width"),
            (
                "entry_sampler_config",
                replace(
                    signed,
                    num_experts=2,
                    router_config=replace(signed.router_config, num_experts=2),
                ),
                "centroid",
            ),
            (
                "neuron_config",
                replace(
                    cfg.neuron_config,
                    terminal_config=replace(
                        terminal,
                        sampler_config=signed,
                    ),
                ),
                "centroid",
            ),
            (
                "neuron_config",
                replace(
                    cfg.neuron_config,
                    terminal_config=replace(
                        terminal,
                        routing_tree_config=tree,
                    ),
                ),
                "flat Terminal",
            ),
            ("halting_config", None, "AdaptiveComputationTime"),
            ("halting_config", self.halting_config(), "AdaptiveComputationTime"),
            (
                "halting_config",
                replace(
                    act, hidden_state_mode=HaltingHiddenStateModeOptions.ACCUMULATED
                ),
                "RAW",
            ),
            ("halting_config", replace(act, min_steps=3), "owner step limit"),
            ("halting_config", replace(act, ponder_cost_weight=1.0), "zero ponder"),
            (
                "halting_config",
                replace(
                    act,
                    halting_gate_config=replace(act.halting_gate_config, input_dim=7),
                ),
                "input_dim",
            ),
            ("stopping_config", RavenConfig(), "stopping"),
        ):
            with self.subTest(field=field, message=message):
                before = torch.get_rng_state()
                error = TypeError if field == "halting_owner" else ValueError
                with self.assertRaisesRegex(error, message):
                    replace(cfg, **{field: value}).build()
                torch.testing.assert_close(before, torch.get_rng_state())

    def test_strict_granularity_restore_and_legacy_default(self):
        cfg = self.configuration(
            neuron_config=self.full_sampler_neuron_config(
                model_config=encoder_stack(embedding_dim=self.input_dim, num_layers=1)
            )
        )
        sequence = NeuronHaltingGranularityOptions.SEQUENCE
        token = NeuronHaltingGranularityOptions.TOKEN
        with torch.random.fork_rng():
            torch.manual_seed(130)
            legacy = cfg.build().eval()
            after = torch.get_rng_state()
            torch.manual_seed(130)
            explicit = replace(cfg, halting_granularity=sequence).build().eval()
            torch.testing.assert_close(torch.get_rng_state(), after)
        self.assertIs(legacy.halting_granularity, sequence)
        torch.testing.assert_close(explicit.state_dict(), legacy.state_dict())
        explicit.load_state_dict(legacy.state_dict(), strict=True)

        # A legacy whole-module pickle predates both the config field and
        # the resolved runtime attribute.
        del legacy.halting_granularity
        del legacy.cfg.halting_granularity
        restored = pickle.loads(pickle.dumps(legacy))
        self.assertIs(restored.halting_granularity, sequence)
        token_cfg = replace(cfg, halting_granularity=token)
        original = token_cfg.build().eval()
        self.assertTrue(original.sequence_preserve_positions)
        self.assertEqual(original.state_dict().keys(), restored.state_dict().keys())
        target = token_cfg.build().eval()
        target.load_state_dict(original.state_dict(), strict=True)
        self.assertIs(target.halting_granularity, token)
        self.assertIs(pickle.loads(pickle.dumps(target)).halting_granularity, token)

        inputs = torch.arange(24, dtype=torch.float32).reshape(2, 3, 4)
        for source, loaded in ((restored, explicit), (original, target)):
            outputs = []
            for cluster in (source, loaded):
                cluster.entry_sampler = ScriptedSampler([0, 1], [0.8, 0.2])
                first = cluster.cluster["neuron_1_1_1"]
                first.terminal.sampler = ScriptedSampler(
                    [self.terminal_connection_index(first.terminal, (1, 1, 1))], [1.0]
                )
                output, trace = cluster(
                    TransformerEncoderLayerState(inputs), return_trace=True
                )
                self.assertEqual(trace.entry_token_act is None, source is restored)
                outputs.append(output.hidden)
            torch.testing.assert_close(*outputs, rtol=0, atol=0)

    def test_token_granularity_requires_winner_and_stable_positions(self):
        cfg = self.configuration(
            halting_granularity=NeuronHaltingGranularityOptions.TOKEN
        )
        for invalid in ("TOKEN", False):
            with self.assertRaisesRegex(TypeError, "halting_granularity"):
                replace(cfg, halting_granularity=invalid).build()
        for owner in (None, NeuronHaltingOwnerOptions.CLUSTER):
            with self.assertRaisesRegex(ValueError, "WINNING_NEURON"):
                replace(cfg, halting_owner=owner).build()
        for policy in (None, ExpansionPolicy(owner=ExpansionOwner.NEURON)):
            stack = encoder_stack(embedding_dim=self.input_dim, num_layers=1)
            stack.layer_config.sequence_expansion_config = expansion_config(
                policy=policy, positional_embedding_config=None
            )
            expanding = self.full_sampler_neuron_config(model_config=stack)
            region = NeuronRegionConfig((3, 1, 1), (3, 1, 1), expanding.nucleus_config)
            for altered in (
                replace(cfg, neuron_config=expanding),
                replace(cfg, nucleus_regions=(region,)),
            ):
                with self.assertRaisesRegex(ValueError, "unchanged token positions"):
                    altered.build()

    def test_nested_cluster_preserves_legacy_nucleus_identity(self):
        # Nucleus identity recorded on 549ad9ec, before granularity was added.
        legacy = "8d308537e7fdc196a974d52a3ccbf57f8498feb27d892c154b446de9824a2af6"
        for mode in (None, *NeuronHaltingGranularityOptions):
            inner = self.configuration(halting_granularity=mode)
            identity = inner.architecture_identity(NucleusConfig(model_config=inner))
            if mode is NeuronHaltingGranularityOptions.TOKEN:
                self.assertNotEqual(identity.hex(), legacy)
            else:
                self.assertEqual(identity.hex(), legacy)

    def test_reference_run_rejects_winner_owned_halting(self):
        cluster = self.configuration().build().eval()
        token = ReferenceRun.current.set(object())
        try:
            with self.assertRaisesRegex(ValueError, "Reference inference"):
                cluster(TransformerEncoderLayerState(hidden=torch.ones(2, 1, 4)))
        finally:
            ReferenceRun.current.reset(token)

    @unittest.skipUnless(
        torch.distributed.is_available() and torch.distributed.is_gloo_available(),
        "requires Gloo",
    )
    def test_ddp_reduces_predictor_gradients_across_disjoint_winners(self):
        cfg = self.configuration(
            neuron_config=self.full_sampler_neuron_config(
                model_config=encoder_stack(embedding_dim=self.input_dim, num_layers=1)
            )
        )
        with tempfile.TemporaryDirectory() as directory:
            torch.multiprocessing.spawn(
                _distributed_winner,
                args=(str(Path(directory) / "rendezvous"), cfg),
                nprocs=2,
                join=True,
            )

    def test_cross_owner_restore_fails_before_topology_mutation(self):
        winner = self.configuration().build()
        legacy = self.configuration(halting_owner=None).build()
        for source, target in ((winner, legacy), (legacy, winner)):
            with self.subTest(owner=target.halting_owner):
                source.cluster["neuron_3_1_1"] = source.initialize_neuron(3, 1, 1)
                before = tuple(target.cluster.items())
                with self.assertRaisesRegex(RuntimeError, "halting owner"):
                    target.load_state_dict(source.state_dict(), strict=True)
                self.assertEqual(tuple(target.cluster.items()), before)
                del source.cluster["neuron_3_1_1"]

    def test_strict_restore_checks_each_route_parameter(self):
        cfg = self.configuration()
        source = cfg.build()
        target = cfg.build()
        key = "cluster.neuron_1_1_1.route_halting_model.halting_gate_model.layers.0.model.bias_params"
        for missing in (True, False):
            with self.subTest(missing=missing):
                state = source.state_dict()
                if missing:
                    del state[key]
                else:
                    state[key + "_extra"] = state[key]
                with self.assertRaisesRegex(RuntimeError, "route_halting_model"):
                    target.load_state_dict(state, strict=True)

    def test_grown_gate_follows_runtime_optimizer_restore_and_prune(self):
        for mitosis in (False, True):
            with self.subTest(mitosis=mitosis):
                cfg = self.configuration(
                    growth_threshold=1,
                    pruning_threshold=1,
                    mitosis_initialization_flag=mitosis,
                )
                cluster = cfg.build().double()
                parent = cluster.cluster["neuron_2_1_1"]
                parent.route_halting_model.eval()
                parent_gate = parent.route_halting_model.halting_gate_model
                parent_gate.layers[0].model.bias_params.requires_grad_(False)
                with torch.no_grad():
                    parent_gate.layers[0].model.weight_params.fill_(3.0)
                optimizer = torch.optim.Adam(cluster.parameters())
                trainer = SimpleNamespace(
                    optimizers=[optimizer], lr_scheduler_configs=[]
                )
                callback = NeuronClusterOptimizerSyncCallback()
                callback.on_fit_start(trainer, cluster)
                plasticity = cluster._NeuronCluster__plasticity
                parent.batch_counter.fill_(1)
                plasticity.check_neuron_growth(None, NeuronClusterForwardContext())
                callback.sync_optimizers(trainer, cluster)
                child = cluster.cluster["neuron_3_1_1"]
                gate = child.route_halting_model.halting_gate_model
                self.assertFalse(gate.training)
                self.assertFalse(gate.layers[0].model.bias_params.requires_grad)
                self.assertEqual(
                    gate.layers[0].model.weight_params.dtype, torch.float64
                )
                self.assertTrue(
                    set(gate.parameters()).isdisjoint(parent_gate.parameters())
                )
                if mitosis:
                    torch.testing.assert_close(
                        gate.state_dict(), parent_gate.state_dict()
                    )
                params = [
                    p for group in optimizer.param_groups for p in group["params"]
                ]
                self.assertCountEqual(
                    [id(p) for p in params], [id(p) for p in cluster.parameters()]
                )
                self.assertTrue(
                    {id(p) for p in gate.parameters()}
                    <= callback.membership.post_wrap_parameter_ids
                )
                restored = cfg.build().double().eval()
                before = torch.get_rng_state()
                restored.load_state_dict(cluster.state_dict(), strict=True)
                torch.testing.assert_close(before, torch.get_rng_state())
                torch.testing.assert_close(restored.state_dict(), cluster.state_dict())
                self.assertFalse(
                    restored.cluster["neuron_3_1_1"].route_halting_model.training
                )
                optimizer.state[gate.layers[0].model.weight_params]["step"] = (
                    torch.tensor(1.0)
                )
                plasticity.check_neuron_atrophy(NeuronClusterForwardContext())
                callback.sync_optimizers(trainer, cluster)
                self.assertNotIn("neuron_3_1_1", cluster.cluster)
                self.assertTrue(set(gate.parameters()).isdisjoint(optimizer.state))
                self.assertTrue(
                    set(gate.parameters()).isdisjoint(
                        optimizer.param_groups[0]["params"]
                    )
                )
                callback.on_fit_end(trainer, cluster)

    def test_route_monitor_distinguishes_gate_calls_and_exit_causes(self):
        cfg = self.configuration(
            neuron_config=self.full_sampler_neuron_config(
                model_config=encoder_stack(embedding_dim=self.input_dim, num_layers=1)
            )
        )
        cluster = cfg.build().eval()
        cluster.entry_sampler = ScriptedSampler([0, 1], [0.8, 0.2])
        first = cluster.cluster["neuron_1_1_1"]
        with torch.no_grad():
            for parameter in first.route_halting_model.parameters():
                parameter.zero_()
        host = FakeLightningModule(cluster)
        trainer = SimpleNamespace(global_step=0)
        halting = HaltingMonitorCallback()
        halting.setup(trainer, host, "fit")
        self.addCleanup(halting.on_fit_end, trainer, host)
        self.assertFalse(hasattr(first.route_halting_model, "_usage_tracker"))
        monitor = NeuronClusterMonitorCallback(log_every_n_steps=1)
        monitor.on_fit_start(trainer, host)
        self.addCleanup(monitor.on_fit_end, trainer, host)
        for target, escaped, threshold in (
            ((1, 1, 1), False, False),
            ((0, 1, 1), True, False),
            ((1, 1, 1), False, True),
        ):
            if threshold:
                with torch.no_grad():
                    gate = first.route_halting_model.halting_gate_model
                    gate.layers[0].model.bias_params.fill_(10.0)
            first.terminal.sampler = ScriptedSampler(
                [self.terminal_connection_index(first.terminal, target)], [1.0]
            )
            _, trace = cluster(
                TransformerEncoderLayerState(hidden=torch.ones(2, 3, 4)),
                return_trace=True,
            )
            self.assertTrue(trace.entry_gate_scored_mask.all())
            trace.entry_gate_scored_mask.zero_()
            host.global_step += 1
            host.logged_scalars.clear()
            monitor.on_train_batch_end(trainer, host, None, None, 0)
            metrics = {k.split("/")[-1]: float(v) for k, v in host.logged_scalars}
            self.assertEqual(metrics["gate_scored_count"], 2)
            self.assertEqual(
                metrics["contributing_score_count"], 0 if escaped or threshold else 2
            )
            self.assertEqual(metrics["threshold_halt_count"], 2 if threshold else 0)
            self.assertEqual(
                metrics["forced_halt_count"], 0 if escaped or threshold else 2
            )
            self.assertEqual(metrics["winner_escape_count"], 2 if escaped else 0)
