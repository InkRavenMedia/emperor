"""Contracts at the boundary between a Neuron and its child modules."""

from dataclasses import replace
from types import SimpleNamespace
from typing import cast
from unittest.mock import patch

import torch
from torch import Tensor, nn

from emperor.compression import CompressionAxisOptions
from emperor.layers import (
    AttentionResidualConfig,
    LayerState,
    RecurrentCompressionConfig,
)
from emperor.neuron import (
    Axons,
    AxonsConfig,
    Neuron,
    NeuronConfig,
    Nucleus,
    NucleusConfig,
    Terminal,
    TerminalConfig,
    TerminalRoutingTreeConfig,
    TerminalRoutingTreeDepthOptions,
)
from emperor.neuron._terminal.routing import RoutingTreeDelegate
from emperor.sampler import CentroidRouterConfig
from emperor.transformer import (
    TransformerDecoderLayerState,
    TransformerEncoderLayerState,
)
from unit.test_memory import make_memory_config
from unit.test_neuron import NeuronTestCase
from unit.test_transformer import encoder_stack


class TestNeuronOwnerIntegrity(NeuronTestCase):
    def test_winner_rejects_a_non_act_gate_without_registering_it(self):
        neuron = Neuron(self.neuron_config())
        before = tuple(neuron.state_dict())
        with self.assertRaisesRegex(TypeError, "requires an ACT route predictor"):
            neuron.initialize_route_halting(self.halting_config(), self.input_dim)
        self.assertIsNone(neuron.route_halting_model)
        self.assertEqual(tuple(neuron.state_dict()), before)

    def test_nested_state_loss_is_added_once_and_failure_does_not_leak_a_recorder(self):
        neuron = Neuron(self.neuron_config()).eval()
        self.assertIsNone(neuron.nucleus.processing_iteration_schedule)
        source = torch.arange(8, dtype=torch.float).reshape(2, 4).requires_grad_()
        hidden = source * 2
        state = LayerState(hidden=hidden, loss=source.sum())
        with patch.object(
            neuron.nucleus.model,
            "forward_state",
            create=True,
            side_effect=[hidden, state],
        ) as process:
            with self.assertRaisesRegex(
                TypeError, "forward_state must return LayerState"
            ):
                neuron(source)
            output, probabilities, destinations, total_loss = neuron(source)
        self.assertEqual(process.call_count, 2)
        torch.testing.assert_close(output, hidden)
        observed: list[Tensor] = []

        def capture(logits: Tensor, candidates: Tensor, selected: Tensor) -> None:
            observed.append(selected)

        expected_probs, expected_destinations, route_loss = neuron.route_signal(
            hidden, observe_routes=capture
        )
        self.assertIs(observed[0], expected_destinations)
        torch.testing.assert_close(probabilities, expected_probs)
        torch.testing.assert_close(destinations, expected_destinations)
        torch.testing.assert_close(total_loss, route_loss + source.sum())
        (gradient,) = torch.autograd.grad(total_loss - route_loss, source)
        torch.testing.assert_close(gradient, torch.ones_like(source))
        self.assertIsNone(neuron.process_signal_state(source).loss)

    def test_nucleus_rejects_flat_sequence_hidden_before_running_its_model(self):
        nucleus = Nucleus(NucleusConfig(model_config=self.projection_config()))
        with self.assertRaisesRegex(ValueError, "sequence nucleus"):
            nucleus(TransformerEncoderLayerState(hidden=torch.ones(2, self.input_dim)))

    def test_compression_configuration_and_sequence_execution_share_the_feature_width(
        self,
    ):
        template = self.full_sampler_neuron_config(
            model_config=encoder_stack(embedding_dim=self.input_dim, num_layers=1)
        )
        invalid_width = RecurrentCompressionConfig(
            input_dim=self.input_dim + 1, max_slots=2
        )
        feature_axis = RecurrentCompressionConfig(
            axis=CompressionAxisOptions.FEATURE, max_slots=2
        )
        for value, error in (
            (object(), TypeError),
            (invalid_width, ValueError),
            (feature_axis, ValueError),
        ):
            before = torch.random.get_rng_state().clone()
            with self.assertRaisesRegex(error, "sequence_compression_config"):
                Neuron(replace(template, sequence_compression_config=value))
            torch.testing.assert_close(torch.random.get_rng_state(), before)

        config = replace(
            template,
            sequence_compression_config=RecurrentCompressionConfig(max_slots=2),
            sequence_residual_config=AttentionResidualConfig(
                residual_dim=self.input_dim, block_size=1, rms_norm_epsilon=1e-6
            ),
        )
        neuron = Neuron(config)
        with self.assertRaisesRegex(ValueError, "whole-sequence input"):
            neuron(torch.ones(2, self.input_dim))
        self.assertEqual(neuron.batch_counter.item(), 0)
        state = TransformerEncoderLayerState(hidden=torch.randn(2, 5, self.input_dim))
        result = neuron(state)
        self.assertEqual(result.hidden.shape, state.hidden.shape)
        self.assertTrue(torch.isfinite(result.hidden).all())
        self.assertEqual(neuron.batch_counter.item(), 1)

    def test_terminal_validates_shape_tree_type_and_local_leaf_width_before_build(self):
        config = self.terminal_config(sampler_config=self.sampler_config(top_k=10))
        before = torch.random.get_rng_state().clone()
        with self.assertRaisesRegex(TypeError, "TerminalConnectionShapeOptions"):
            Terminal.VALIDATOR.validate_connection_shape(
                replace(config, connection_shape="box")
            )
        with self.assertRaisesRegex(TypeError, "TerminalRoutingTreeConfig"):
            Terminal(replace(config, routing_tree_config=object()))
        config.routing_tree_config = TerminalRoutingTreeConfig(
            depth=TerminalRoutingTreeDepthOptions.TWO,
            direction_branch_counts=(2,),
            direction_top_k=(1,),
        )
        with self.assertRaisesRegex(
            ValueError,
            r"leaf \d+ contains 9 connections, fewer than sampler_config.top_k=10",
        ):
            Terminal(config)
        torch.testing.assert_close(torch.random.get_rng_state(), before)

    def test_routing_variants_require_a_flat_terminal_at_either_tree_level(self):
        sampler = self.sampler_config(top_k=1)
        variant = replace(
            sampler,
            router_config=CentroidRouterConfig(
                input_dim=self.input_dim,
                num_experts=self.terminal_total_connections(),
                noisy_topk_flag=False,
            ),
        )
        for leaf, direction in ((variant, sampler), (sampler, variant)):
            config = self.terminal_config(sampler_config=leaf)
            config.routing_tree_config = TerminalRoutingTreeConfig(
                depth=TerminalRoutingTreeDepthOptions.TWO,
                direction_branch_counts=(2,),
                direction_top_k=(1,),
                direction_sampler_config=direction,
            )
            before = torch.random.get_rng_state()
            with self.assertRaisesRegex(ValueError, "require a flat Terminal"):
                Terminal(config)
            torch.testing.assert_close(torch.random.get_rng_state(), before)

    def test_owner_requires_its_own_config_instead_of_unwrapping_other_objects(self):
        config = self.neuron_config()
        wrapper = SimpleNamespace(
            neuron_config=config,
            axons_config=config.axons_config,
            nucleus_config=config.nucleus_config,
            terminal_config=config.terminal_config,
        )
        before = torch.random.get_rng_state().clone()
        with self.assertRaisesRegex(TypeError, "NeuronConfig"):
            Neuron(cast(NeuronConfig, wrapper))
        with self.assertRaisesRegex(TypeError, "AxonsConfig"):
            Axons(cast(AxonsConfig, wrapper))
        with self.assertRaisesRegex(TypeError, "NucleusConfig"):
            Nucleus(cast(NucleusConfig, wrapper))
        with self.assertRaisesRegex(TypeError, "TerminalConfig"):
            Terminal(cast(TerminalConfig, wrapper))
        with self.assertRaisesRegex(TypeError, "overrides.*NeuronConfig"):
            Neuron(config, cast(NeuronConfig, wrapper))
        with self.assertRaisesRegex(TypeError, "overrides.*AxonsConfig"):
            Axons(AxonsConfig(), cast(AxonsConfig, wrapper))
        with self.assertRaisesRegex(TypeError, "overrides.*NucleusConfig"):
            Nucleus(NucleusConfig(), cast(NucleusConfig, wrapper))
        with self.assertRaisesRegex(TypeError, "overrides.*TerminalConfig"):
            Terminal(TerminalConfig(), cast(TerminalConfig, wrapper))
        torch.testing.assert_close(torch.random.get_rng_state(), before)

    def test_invalid_sequence_never_reaches_a_child_or_advances_the_counter(self):
        calls: list[nn.Module] = []

        def observe_call(module: nn.Module, inputs: tuple[object, ...]) -> None:
            calls.append(module)

        for compressed in (False, True):
            for embedded in (False, True):
                cfg = self.full_sampler_neuron_config(
                    embedded, encoder_stack(embedding_dim=self.input_dim, num_layers=1)
                )
                if compressed:
                    cfg.sequence_compression_config = RecurrentCompressionConfig(
                        input_dim=self.input_dim, max_slots=2
                    )
                neuron = Neuron(cfg)
                for child in neuron.children():
                    child.register_forward_pre_hook(observe_call)
                for state_type in (
                    TransformerEncoderLayerState,
                    TransformerDecoderLayerState,
                ):
                    for shape in ((2, 4), (2, 3, 1), (2, 3, 5), (2, 2, 3, 4)):
                        with self.subTest(
                            shape=shape,
                            compressed=compressed,
                            embedded=embedded,
                            state=state_type.__name__,
                        ):
                            with self.assertRaisesRegex(ValueError, "Neuron"):
                                neuron(state_type(torch.ones(shape)))
                            self.assertEqual(neuron.batch_counter.item(), 0)
                            self.assertEqual(calls, [])

    def test_sequence_residual_errors_precede_child_initialization(self):
        residual = AttentionResidualConfig(
            residual_dim=self.input_dim + 1, block_size=1, rms_norm_epsilon=1e-6
        )
        for supplied, expected in ((object(), TypeError), (residual, ValueError)):
            with self.subTest(supplied=supplied):
                cfg = replace(self.neuron_config(), sequence_residual_config=supplied)
                before = torch.random.get_rng_state().clone()
                with self.assertRaisesRegex(expected, "sequence_residual_config"):
                    Neuron(cfg)
                torch.testing.assert_close(torch.random.get_rng_state(), before)

    def test_existing_neuron_uses_built_terminal_width_after_template_edit(self):
        cfg = self.neuron_config(coordinate_embedding_flag=True)
        neuron = Neuron(cfg).eval()
        original_input = torch.ones(2, self.input_dim)
        before = neuron(original_input)
        assert cfg.terminal_config is not None
        cfg.terminal_config.input_dim = 1

        torch.testing.assert_close(neuron(original_input), before)
        for interface in (neuron.process_signal, neuron.route_signal):
            with self.assertRaisesRegex(ValueError, "feature dimension"):
                interface(torch.ones(2, 1))

    def test_route_observer_cannot_overwrite_connection_coordinates(self):
        terminal = Terminal(self.terminal_config()).eval()
        inputs = torch.randn(2, self.input_dim)
        original = terminal.neuron_connections.clone()
        expected = terminal(inputs)

        def modify_candidates(
            logits: Tensor, candidates: Tensor, selected: Tensor
        ) -> None:
            candidates.fill_(42)

        torch.testing.assert_close(
            terminal(inputs, observe_routes=modify_candidates), expected
        )
        torch.testing.assert_close(terminal.neuron_connections, original)
        torch.testing.assert_close(terminal(inputs), expected)

    def test_sequence_memory_sees_only_valid_rows_in_token_order(self):
        axons = Axons(AxonsConfig(memory_config=make_memory_config())).eval()
        assert axons.memory_model is not None
        source = torch.arange(24, dtype=torch.float).reshape(2, 4, 3).transpose(1, 2)
        self.assertFalse(source.is_contiguous())
        partial = torch.tensor([[False, True, False], [True, False, True]])
        observed: list[Tensor] = []

        def capture_inputs(module: nn.Module, inputs: tuple[Tensor, ...]) -> None:
            observed.append(inputs[0])

        for padding in (None, torch.ones_like(partial), partial):
            valid = ~padding if padding is not None else torch.ones_like(partial)
            expected = source.clone()
            if valid.any():
                expected[valid] = axons.memory_model(source[valid])
            observed.clear()
            hook = axons.memory_model.register_forward_pre_hook(capture_inputs)
            try:
                result = axons.process_sequence(source, padding)
            finally:
                hook.remove()

            torch.testing.assert_close(result, expected)
            if valid.any():
                self.assertEqual(len(observed), 1)
                torch.testing.assert_close(observed[0], source[valid])
            else:
                self.assertIs(result, source)
                self.assertEqual(observed, [])

    def test_tree_preflight_uses_delegate_validator_before_nucleus_build(self):
        cfg = self.full_sampler_neuron_config(
            model_config=encoder_stack(embedding_dim=self.input_dim, num_layers=1)
        )
        assert cfg.terminal_config is not None
        assert cfg.terminal_config.sampler_config is not None
        cfg.terminal_config.sampler_config.top_k = 1
        cfg.terminal_config.routing_tree_config = TerminalRoutingTreeConfig(
            depth=TerminalRoutingTreeDepthOptions.TWO,
            direction_branch_counts=(2,),
            direction_top_k=(1,),
        )
        original = RoutingTreeDelegate.VALIDATOR

        class RejectingValidator(original):
            @classmethod
            def validate_plan_sampler_configs(cls, **kwargs: object) -> None:
                raise ValueError("substituted tree preflight")

        before = torch.random.get_rng_state().clone()
        RoutingTreeDelegate.VALIDATOR = RejectingValidator
        try:
            with self.assertRaisesRegex(ValueError, "substituted tree preflight"):
                Neuron(cfg)
        finally:
            RoutingTreeDelegate.VALIDATOR = original
        torch.testing.assert_close(torch.random.get_rng_state(), before)

    def test_axons_keep_finite_padding_bias_and_skip_negative_infinity(self):
        axons = Axons(AxonsConfig(memory_config=make_memory_config())).eval()
        assert axons.memory_model is not None
        source = torch.arange(24, dtype=torch.float).reshape(2, 3, 4)
        mask = torch.tensor([[0.5, -torch.inf, 0.0], [-0.5, 0.0, -torch.inf]])
        expected = source.clone()
        valid = torch.isfinite(mask)
        expected[valid] = axons.memory_model(source[valid])
        torch.testing.assert_close(axons.process_sequence(source, mask), expected)
