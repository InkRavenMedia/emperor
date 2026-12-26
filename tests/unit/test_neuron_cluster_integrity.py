from dataclasses import replace
from unittest.mock import Mock, patch

import torch

from emperor.halting import ContinuousStabilityConfig, ReferenceRun
from emperor.layers import (
    AttentionResidualConfig,
    LastLayerBiasOptions,
    LayerStack,
    RecurrentCompressionConfig,
)
from emperor.neuron import (
    FixedRoundsExitConfig,
    NeuronClusterConfig,
    NeuronSequenceRoutingOptions,
    TerminalRoutingTreeConfig,
    TerminalRoutingTreeDepthOptions,
    WeightedReadinessVoteConfig,
)
from emperor.sampler import BranchRouterConfig, CentroidRouterConfig, RouterConfig
from emperor.transformer import (
    TransformerDecoderLayerState,
    TransformerEncoderLayerState,
)
from unit.test_neuron import NeuronTestCase
from unit.test_neuron_local_routing import _local_cluster, _local_tensor_config


class TestNeuronClusterIntegrity(NeuronTestCase):
    def config(self, **options) -> NeuronClusterConfig:
        return NeuronClusterConfig(
            x_axis_total_neurons=2,
            y_axis_total_neurons=1,
            z_axis_total_neurons=1,
            initial_x_axis_total_neurons=1,
            max_steps=1,
            neuron_config=self.full_sampler_neuron_config(),
            **options,
        )

    def test_invalid_routing_options_fail_before_construction(self) -> None:
        for key, value in (
            ("sequence_routing_mode", "sequential"),
            ("sequence_routing_mode", "typo"),
            ("sequence_preserve_positions", "False"),
            ("sequence_preserve_positions", 1),
        ):
            with self.subTest(key=key, value=value):
                cfg = self.config(**{key: value})
                before = torch.get_rng_state()
                with self.assertRaisesRegex(TypeError, key):
                    cfg.build()
                torch.testing.assert_close(torch.get_rng_state(), before)

    def test_derived_entry_router_errors_preserve_rng_and_template(self) -> None:
        for count in (1, 2):
            for option in ("random", "fixed"):
                with self.subTest(count=count, option=option):
                    cfg = replace(
                        self.config(),
                        initial_x_axis_total_neurons=count,
                        neuron_config=self.neuron_config(),
                    )
                    sampler = cfg.neuron_config.terminal_config.sampler_config
                    if option == "random":
                        sampler.num_topk_samples = 1
                    else:
                        sampler.router_config.output_dim = 27
                    before = torch.get_rng_state()
                    with self.assertRaisesRegex(
                        ValueError, "num_topk_samples|output_dim"
                    ):
                        cfg.build()
                    torch.testing.assert_close(torch.get_rng_state(), before)
                    self.assertEqual(sampler.num_experts, 27)

    def test_invalid_learning_policy_rejected_before_reading_exit_or_rng(self) -> None:
        centroid = self.sampler_config(
            router_config=CentroidRouterConfig(
                input_dim=self.input_dim,
                num_experts=self.terminal_total_connections(),
                noisy_topk_flag=False,
            )
        )
        for option in ("plain", "stopping", "centroid"):
            with self.subTest(option=option):
                cfg = self.config(learning_config=object())
                if option == "stopping":
                    cfg.stopping_config = ContinuousStabilityConfig()
                if option == "centroid":
                    cfg.neuron_config.terminal_config.sampler_config = centroid
                before = torch.get_rng_state()
                with self.assertRaisesRegex(TypeError, "learning_config"):
                    cfg.build()
                torch.testing.assert_close(torch.get_rng_state(), before)

    def test_local_and_prediction_policies_are_checked_before_construction(
        self,
    ) -> None:
        local = _local_tensor_config()
        voting = _local_tensor_config(policy=WeightedReadinessVoteConfig())
        tree = _local_tensor_config()
        tree.neuron_config.terminal_config.routing_tree_config = (
            TerminalRoutingTreeConfig(
                depth=TerminalRoutingTreeDepthOptions.TWO,
                direction_branch_counts=(4,),
                direction_top_k=(2,),
            )
        )
        for config, error, message in (
            (
                self.config(stopping_config=object()),
                TypeError,
                "prediction stopping policy",
            ),
            (
                self.config(stopping_config=ContinuousStabilityConfig(min_steps=3)),
                ValueError,
                "round limit",
            ),
            (
                replace(voting, stopping_config=ContinuousStabilityConfig()),
                ValueError,
                "readiness vote",
            ),
            (
                _local_tensor_config(policy=WeightedReadinessVoteConfig(threshold=1.1)),
                ValueError,
                "must not exceed 1",
            ),
            (
                replace(
                    local, sequence_routing_mode=NeuronSequenceRoutingOptions.SEQUENTIAL
                ),
                ValueError,
                "learned encoder or tensor",
            ),
            (replace(local, beam_width=2), ValueError, "beam_width=1"),
            (
                replace(local, halting_config=self.halting_config()),
                ValueError,
                "replaces cluster halting",
            ),
            (
                replace(local, routing_balance_loss_weight=0.1),
                ValueError,
                "zero routing_balance",
            ),
            (tree, ValueError, "flat Terminal sampler"),
            (
                replace(tree, routing_balance_loss_weight=0.1),
                ValueError,
                "flat terminal router",
            ),
        ):
            with self.subTest(message=message):
                before = torch.get_rng_state()
                with self.assertRaisesRegex(error, message):
                    config.build()
                torch.testing.assert_close(torch.get_rng_state(), before)

    def test_readiness_rejects_an_incompatible_model_from_a_gate_template(self):
        template = replace(
            self.halting_config().halting_gate_config, input_dim=None, output_dim=None
        )
        policy = WeightedReadinessVoteConfig(model_config=template)
        with patch.object(type(template), "build", return_value=torch.nn.Identity()):
            with self.assertRaisesRegex(TypeError, "must build a LayerStack"):
                policy.build_readiness(self.input_dim)
        self.assertIsInstance(policy.build_readiness(self.input_dim), LayerStack)

    def test_custom_readiness_keeps_the_gate_template_and_checkpoint_identity(self):
        template = replace(
            self.halting_config().halting_gate_config, input_dim=None, output_dim=None
        )
        policy = WeightedReadinessVoteConfig(model_config=template)
        config = _local_tensor_config(policy=policy)
        identity = config.learning_identity()
        model = config.build()
        for neuron in model.cluster.values():
            self.assertIsInstance(neuron.readiness, LayerStack)
            logits = neuron.readiness.forward_hidden(torch.ones(2, 4))
            self.assertEqual(logits.shape, (2, 1))
        output, loss = model(torch.eye(self.input_dim))
        self.assertTrue(torch.isfinite(output).all() and torch.isfinite(loss))
        self.assertIsNone(template.input_dim)
        self.assertIsNone(template.output_dim)
        self.assertEqual(config.learning_identity(), identity)
        config.build().load_state_dict(model.state_dict(), strict=True)
        template.hidden_dim += 1
        self.assertNotEqual(config.learning_identity(), identity)
        with self.assertRaisesRegex(RuntimeError, "learning"):
            config.build().load_state_dict(model.state_dict(), strict=True)

    def test_centroid_and_branch_routers_have_distinct_entry_contracts(self) -> None:
        config = _local_tensor_config()
        terminal = config.neuron_config.terminal_config
        count = self.terminal_total_connections()
        sampler = terminal.sampler_config
        sampler.router_config = CentroidRouterConfig(
            input_dim=self.input_dim, num_experts=count, noisy_topk_flag=False
        )
        before = torch.get_rng_state()
        with self.assertRaisesRegex(ValueError, "separate entry_sampler_config"):
            config.build()
        torch.testing.assert_close(torch.get_rng_state(), before)
        with self.assertRaisesRegex(ValueError, "Signed centroid"):
            replace(config, beam_width=2).build()
        with self.assertRaisesRegex(ValueError, "Signed centroid"):
            replace(
                config,
                learning_config=replace(
                    config.learning_config, exit=WeightedReadinessVoteConfig()
                ),
            ).build()
        with self.assertRaisesRegex(ValueError, "Routing variants"):
            replace(config, routing_balance_loss_weight=0.1).build()
        explicit = self.sampler_config(num_experts=2)
        model = replace(config, entry_sampler_config=explicit).build()
        self.assertIs(type(model.entry_sampler_config.router_config), RouterConfig)

        projection = self.router_config(self.input_dim, count).model_config
        projection.last_layer_bias_option = LastLayerBiasOptions.DISABLED
        sampler.normalize_probabilities_flag = True
        sampler.router_config = BranchRouterConfig(
            input_dim=self.input_dim,
            num_experts=count,
            noisy_topk_flag=False,
            model_config=projection,
        )
        model = config.build()
        entry = model.entry_sampler_config.router_config
        self.assertIs(type(entry), RouterConfig)
        self.assertEqual(entry.num_experts, 2)
        self.assertIsInstance(sampler.router_config, BranchRouterConfig)
        self.assertEqual(sampler.router_config.num_experts, count)
        output, loss = model(torch.eye(self.input_dim))
        self.assertTrue(torch.isfinite(output).all() and torch.isfinite(loss))

    def test_sequential_backbone_requires_a_configured_nucleus(self):
        cfg = self.config()
        with self.assertRaisesRegex(ValueError, "requires learning_config"):
            cfg.learning_identity()
        with self.assertRaisesRegex(ValueError, "sequential routing"):
            cfg.sequential_backbone_config()
        cfg.sequence_routing_mode = NeuronSequenceRoutingOptions.SEQUENTIAL
        self.assertIs(
            cfg.sequential_backbone_config(),
            cfg.neuron_config.nucleus_config.model_config,
        )
        cfg.neuron_config.nucleus_config.model_config = None
        with self.assertRaisesRegex(ValueError, "nucleus model_config"):
            cfg.sequential_backbone_config()

    def test_reusing_template_cannot_change_existing_cluster(self) -> None:
        cfg = self.config(growth_threshold=5)
        model = cfg.build()
        cfg.growth_local_maturity_flag = True
        self.assertTrue(cfg.build().growth_local_maturity_flag)
        cfg.sequence_routing_mode = NeuronSequenceRoutingOptions.LEARNED
        self.assertFalse(model.growth_local_maturity_flag)
        model(torch.ones(2, 4))

    def test_eval_skips_training_counter_snapshot(self) -> None:
        model = (
            self.config(growth_threshold=2, escape_driven_growth_flag=True)
            .build()
            .eval()
        )
        with patch.object(
            model._NeuronCluster__plasticity.counters, "capture_growth_counter_baseline"
        ) as capture:
            model(torch.ones(2, 4))
        capture.assert_not_called()

    def test_reference_checks_rows_and_enters_before_requiring_readout(self) -> None:
        model = (
            self.config(sequence_routing_mode=NeuronSequenceRoutingOptions.LEARNED)
            .build()
            .eval()
        )
        hidden = torch.arange(24.0).reshape(2, 3, 4).requires_grad_()
        padding = torch.tensor([[False, True, False], [True, True, False]])
        reference = Mock(spec=ReferenceRun)
        token = ReferenceRun.current.set(reference)
        try:
            with self.assertRaisesRegex(ValueError, "aligned encoder samples"):
                model(TransformerDecoderLayerState(hidden))
            with self.assertRaisesRegex(ValueError, "at least one valid"):
                model(
                    TransformerEncoderLayerState(
                        hidden, key_padding_mask=torch.ones_like(padding)
                    )
                )
            reference.enter.assert_not_called()
            with self.assertRaisesRegex(ValueError, "bound task readout"):
                model(TransformerEncoderLayerState(hidden, key_padding_mask=padding))
            reference.enter.assert_called_once()
            owner, features, cap = reference.enter.call_args.args
            self.assertIs(owner, model)
            self.assertEqual(cap, model.max_steps + 1)
            self.assertFalse(features.requires_grad)
            torch.testing.assert_close(
                features, hidden.masked_fill(padding[..., None], 0)
            )
        finally:
            ReferenceRun.current.reset(token)

    def test_local_training_rejects_incompatible_inputs_before_sampling(self):
        model = _local_cluster(FixedRoundsExitConfig(rounds=1)).train()
        hidden = torch.randn(2, 3, 4)
        sampler = model.entry_sampler
        with patch.object(sampler, "sample_probabilities_and_indices") as sample:
            with self.assertRaisesRegex(TypeError, "TransformerEncoderLayerState"):
                model(TransformerDecoderLayerState(hidden))
            with (
                patch("torch.distributed.is_initialized", return_value=True),
                patch("torch.distributed.get_world_size", return_value=2),
                self.assertRaisesRegex(ValueError, "single-device training"),
            ):
                model(TransformerEncoderLayerState(hidden))
            sample.assert_not_called()
        result = model(TransformerEncoderLayerState(hidden))
        self.assertEqual(result.hidden.shape, hidden.shape)
        self.assertTrue(torch.isfinite(result.hidden).all())

    def test_bad_checkpoint_names_cannot_remove_live_neurons(self) -> None:
        for alias in ("neuron_-1_1_1", "neuron_2_1_X", "neuron-2-1-1", "cell-2"):
            with self.subTest(alias=alias):
                model = self.config(growth_threshold=1).build()
                model(torch.ones(2, 4))
                self.assertEqual(len(model.cluster), 2)
                original = tuple(model.cluster.items())
                valid = model.state_dict()
                malformed = {
                    key.replace("neuron_2_1_1", alias): tensor
                    for key, tensor in valid.items()
                }
                with self.assertRaisesRegex(RuntimeError, "non-canonical"):
                    model.load_state_dict(malformed)
                self.assertEqual(tuple(model.cluster.items()), original)
                self.assertFalse(model.checkpoint_removed_parameter_ids)
                self.assertFalse(model.growth_counters_are_global)
                model.load_state_dict(valid)
                self.assertTrue(model.growth_counters_are_global)

    def test_invalid_warmup_fails_before_topology_updates(self) -> None:
        cfg = self.config(growth_threshold=1, growth_warmup_steps=5)
        source = cfg.build()
        source(torch.ones(2, 4))
        target = replace(cfg, growth_warmup_steps=2).build()
        with self.assertRaisesRegex(RuntimeError, "warmup"):
            target.load_state_dict(source.state_dict())
        self.assertEqual(tuple(target.cluster), ("neuron_1_1_1",))
        self.assertFalse(target.growth_counters_are_global)

    def test_escape_grid_rejected_before_removing_live_neurons(self) -> None:
        cfg = self.config(growth_threshold=1, escape_driven_growth_flag=True)
        target = cfg.build()
        target(torch.ones(2, 4))
        original = tuple(target.cluster.items())
        self.assertEqual(len(original), 2)
        valid = cfg.build().state_dict()
        grid = valid["escape_counts"]
        for invalid in (None, grid[0], grid - 1, grid.float() + 0.5):
            with self.subTest(invalid=invalid):
                state = dict(valid)
                if invalid is None:
                    del state["escape_counts"]
                else:
                    state["escape_counts"] = invalid
                with self.assertRaisesRegex(RuntimeError, "escape_counts"):
                    target.load_state_dict(state)
                self.assertEqual(tuple(target.cluster.items()), original)
                self.assertFalse(target.checkpoint_removed_parameter_ids)
                self.assertFalse(target.growth_counters_are_global)
        target.load_state_dict(valid)
        self.assertEqual(len(target.cluster), 1)
        self.assertTrue(target.growth_counters_are_global)

    def test_load_outcome_depends_only_on_this_cluster(self) -> None:
        cluster = self.config(growth_threshold=2).build()
        composite = torch.nn.ModuleDict(
            {"ordinary": torch.nn.Linear(4, 4), "grid": cluster}
        )
        state = composite.state_dict()
        del state["ordinary.bias"]
        state["grid.cluster.neuron_1_1_1.batch_counter"] = torch.tensor(7)
        result = composite.load_state_dict(state, strict=False)
        self.assertEqual(result.missing_keys, ["ordinary.bias"])
        self.assertTrue(cluster.growth_counters_are_global)
        self.assertEqual(int(cluster.cluster["neuron_1_1_1"].batch_counter), 7)

    def test_copy_error_cannot_mark_counters_global(self) -> None:
        model = self.config(growth_threshold=3).build()
        valid = model.state_dict()
        parameter_name = next(iter(dict(model.named_parameters())))
        state = dict(valid)
        state[parameter_name] = torch.ones(3, 3, 7)
        with self.assertRaisesRegex(RuntimeError, "size mismatch"):
            model.load_state_dict(state)
        self.assertFalse(model.growth_counters_are_global)
        model.load_state_dict(valid)
        self.assertTrue(model.growth_counters_are_global)

    def test_invalid_growth_metadata_is_rejected(self) -> None:
        cfg = self.config(growth_threshold=1)
        for key in (
            "escape_counts",
            "total_growth_count",
            "cluster.neuron_1_1_1.routed_training_calls",
        ):
            with self.subTest(key=key):
                model = cfg.build()
                state = model.state_dict()
                state[key] = torch.tensor(1)
                with self.assertRaisesRegex(RuntimeError, "Unexpected"):
                    model.load_state_dict(state)
                self.assertFalse(model.growth_counters_are_global)

    def test_maturity_requires_current_parent_and_countdown_policy(self) -> None:
        cfg = self.config(
            growth_threshold=1, growth_local_maturity_flag=True, growth_warmup_steps=3
        )
        source = cfg.build()
        source(torch.ones(2, 4))
        state = source.state_dict()
        key = "cluster.neuron_2_1_1.growth_parent_coordinate"
        for parent in (torch.tensor([1]), state[key].float()):
            with self.assertRaisesRegex(RuntimeError, "invalid growth parent"):
                cfg.build().load_state_dict({**state, key: parent})
        no_warmup = replace(cfg, growth_warmup_steps=None).build()
        with self.assertRaisesRegex(RuntimeError, "Unexpected warmup"):
            no_warmup.load_state_dict(state)
        no_warmup(torch.ones(2, 4))
        replace(cfg, growth_warmup_steps=None).build().load_state_dict(
            no_warmup.state_dict()
        )

    def test_restore_clears_newborn_metadata_for_an_original_neuron(self) -> None:
        cfg = self.config(
            growth_threshold=1, growth_local_maturity_flag=True, growth_warmup_steps=3
        )
        original = replace(cfg, initial_x_axis_total_neurons=2).build()
        base = original.state_dict()
        for name in ("warmup_remaining_steps", "growth_parent_coordinate"):
            value = (
                torch.tensor(3)
                if name == "warmup_remaining_steps"
                else torch.tensor([1, 1, 1])
            )
            original.cluster["neuron_2_1_1"].register_buffer(name, value)
        original.load_state_dict(base)
        self.assertEqual(tuple(base), tuple(original.state_dict()))

    def test_distributed_maturity_needs_a_matching_baseline(self) -> None:
        model = self.config(growth_threshold=1, growth_local_maturity_flag=True).build()
        counters = model._NeuronCluster__plasticity.counters
        with patch(
            "emperor.neuron._cluster.counters.GrowthCounters.is_distributed",
            return_value=True,
        ):
            with self.assertRaisesRegex(RuntimeError, "matching forward baseline"):
                counters.synchronize_maturity(None)

    def test_invalid_subconfigurations_fail_before_rng(self) -> None:
        learned = self.config(
            sequence_routing_mode=NeuronSequenceRoutingOptions.LEARNED
        )
        residual = AttentionResidualConfig(
            block_size=1, residual_dim=4, rms_norm_epsilon=-1.0
        )
        with_residual = replace(
            learned.neuron_config, sequence_residual_config=residual
        )
        broken_terminal = replace(learned.neuron_config, terminal_config="x")
        for cfg, error, message in (
            (
                replace(learned, neuron_config=with_residual),
                ValueError,
                "rms_norm_epsilon",
            ),
            (
                replace(learned, neuron_config=broken_terminal),
                TypeError,
                "terminal_config",
            ),
            (
                self.config(halting_config=self.halting_config(threshold=8.0)),
                ValueError,
                "threshold",
            ),
            (
                self.config(routing_balance_loss_weight=True),
                TypeError,
                "routing_balance_loss_weight",
            ),
            (
                self.config(routing_balance_loss_weight=float("nan")),
                ValueError,
                "finite and non-negative",
            ),
            (
                self.config(
                    sequence_routing_mode=NeuronSequenceRoutingOptions.SEQUENTIAL,
                    routing_balance_loss_weight=0.1,
                ),
                ValueError,
                "requires learned routing",
            ),
        ):
            with self.subTest(message=message):
                before = torch.get_rng_state()
                with self.assertRaisesRegex(error, message):
                    cfg.build()
                torch.testing.assert_close(torch.get_rng_state(), before)

    def test_sequence_and_tensor_modes_reject_the_wrong_input(self) -> None:
        sequence = self.config(
            sequence_routing_mode=NeuronSequenceRoutingOptions.LEARNED
        ).build()
        with self.assertRaisesRegex(TypeError, "whole-sequence"):
            sequence(torch.ones(2, 4))
        with self.assertRaisesRegex(ValueError, "sequence routing mode"):
            self.config().build()(TransformerEncoderLayerState(torch.ones(1, 2, 4)))

    def test_mode_specific_options_are_checked_before_allocation(self) -> None:
        from unit.test_neuron_validation_contracts import CustomHaltingConfig

        sequential = NeuronSequenceRoutingOptions.SEQUENTIAL
        learned = NeuronSequenceRoutingOptions.LEARNED
        residual = AttentionResidualConfig(
            block_size=1, residual_dim=4, rms_norm_epsilon=1e-6
        )
        tensor = self.config()
        neuron = tensor.neuron_config
        with_residual = replace(neuron, sequence_residual_config=residual)
        with_block = replace(
            neuron, sequence_residual_config=replace(residual, block_size=2)
        )
        with_compression = replace(
            neuron, sequence_compression_config=RecurrentCompressionConfig(input_dim=4)
        )
        for cfg, message in (
            (replace(tensor, neuron_config=with_compression), "compression"),
            (replace(tensor, neuron_config=with_residual), "residuals"),
            (
                replace(
                    tensor, neuron_config=with_block, sequence_routing_mode=learned
                ),
                "block_size",
            ),
            (self.config(sequence_routing_mode=sequential, beam_width=2), "beams"),
            (
                self.config(sequence_routing_mode=sequential, growth_threshold=2),
                "fixed membership",
            ),
            (
                self.config(
                    sequence_routing_mode=learned,
                    halting_config=CustomHaltingConfig(input_dim=4),
                ),
                "outer halting",
            ),
            (
                self.config(
                    sequence_routing_mode=learned,
                    halting_config=replace(self.halting_config(), min_steps=3),
                ),
                "min_steps",
            ),
        ):
            with self.subTest(message=message):
                before = torch.get_rng_state()
                with self.assertRaisesRegex(ValueError, message):
                    cfg.build()
                torch.testing.assert_close(torch.get_rng_state(), before)
