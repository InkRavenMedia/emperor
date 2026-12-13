import unittest
from copy import deepcopy
from dataclasses import dataclass, replace

import pytest
import torch

from emperor._validation import AdaptiveGroupingTraversal, RecurrentSlotLayout
from emperor.attention import (
    MixerAttentionConfig,
    SelfAttentionConfig,
    SparseTopKAttentionConfig,
)
from emperor.augmentations.adaptive_parameters import (
    AdaptiveLinearLayerConfig,
    AdaptiveParameterAugmentationConfig,
    AdaptiveParameterGroupingScopeOptions,
    AdaptiveParameterInputOrderOptions,
    AdditiveDynamicBiasConfig,
    SumGroupingConfig,
)
from emperor.config import ConfigBase
from emperor.experts import (
    DenseMixtureOfExpertsConfig,
    DroppedTokenOptions,
    ExpertWeightingPositionOptions,
    MixtureOfExpertsLayerConfig,
    RoutingInitializationMode,
    SparseTopKMixtureOfExpertsConfig,
)
from emperor.halting import HaltingHiddenStateModeOptions, StickBreakingConfig
from emperor.layers import (
    ActivationOptions,
    GateConfig,
    HierarchicalReasoningModelRecurrentConfig,
    LastLayerBiasOptions,
    Layer,
    LayerConfig,
    LayerGateOptions,
    LayerNormPositionOptions,
    LayerStack,
    LayerStackConfig,
    LayerState,
    NormalizationOptions,
    RecurrentLayer,
    RecurrentLayerConfig,
    TinyRecursiveModelRecurrentConfig,
)
from emperor.linears import LinearLayerConfig
from emperor.memory import (
    GatedResidualDynamicMemoryConfig,
    MemoryPositionOptions,
)
from emperor.transformer import (
    FeedForwardConfig,
    Transformer,
    TransformerConfig,
    TransformerEncoderBlockLayerConfig,
    TransformerEncoderLayerConfig,
)
from support.adaptive_grouping import grouping_value
from support.attention import build_attention_config


@dataclass
class _NestedConfig(ConfigBase):
    nested: object


def linear_stack(input_dim: int, output_dim: int) -> LayerStackConfig:
    return LayerStackConfig(
        input_dim=input_dim,
        hidden_dim=max(input_dim, output_dim),
        output_dim=output_dim,
        num_layers=1,
        last_layer_bias_option=LastLayerBiasOptions.DEFAULT,
        apply_output_postprocessing_flag=False,
        layer_config=LayerConfig(
            input_dim=input_dim,
            output_dim=output_dim,
            activation=ActivationOptions.DISABLED,
            layer_norm_position=LayerNormPositionOptions.DISABLED,
            residual_config=None,
            dropout_probability=0.0,
            gate_config=None,
            halting_config=None,
            memory_config=None,
            layer_model_config=LinearLayerConfig(
                input_dim=input_dim,
                output_dim=output_dim,
                bias_flag=True,
            ),
        ),
    )


def grouped_linear_config(
    dimension: int,
    scope: AdaptiveParameterGroupingScopeOptions,
) -> AdaptiveLinearLayerConfig:
    return AdaptiveLinearLayerConfig(
        input_dim=dimension,
        output_dim=dimension,
        bias_flag=True,
        adaptive_augmentation_config=AdaptiveParameterAugmentationConfig(
            bias_config=AdditiveDynamicBiasConfig(
                gate_activation=ActivationOptions.DISABLED,
                input_dim=dimension,
                output_dim=dimension,
                decay_config=None,
                model_config=linear_stack(dimension, dimension),
            ),
            grouping_config=grouping_value(scope, 2, input_order="BATCH_FIRST"),
        ),
    )


def grouped_stack(
    dimension: int,
    scope: AdaptiveParameterGroupingScopeOptions,
) -> LayerStackConfig:
    return LayerStackConfig(
        input_dim=dimension,
        hidden_dim=dimension,
        output_dim=dimension,
        num_layers=1,
        last_layer_bias_option=LastLayerBiasOptions.DEFAULT,
        apply_output_postprocessing_flag=False,
        layer_config=LayerConfig(
            input_dim=dimension,
            output_dim=dimension,
            activation=ActivationOptions.DISABLED,
            layer_norm_position=LayerNormPositionOptions.DISABLED,
            residual_config=None,
            dropout_probability=0.0,
            gate_config=None,
            halting_config=None,
            memory_config=None,
            layer_model_config=grouped_linear_config(dimension, scope),
        ),
    )


def memory_config(dimension: int) -> GatedResidualDynamicMemoryConfig:
    return GatedResidualDynamicMemoryConfig(
        input_dim=dimension,
        output_dim=dimension,
        memory_position_option=MemoryPositionOptions.BEFORE_AFFINE,
        test_time_training_learning_rate=None,
        test_time_training_num_inner_steps=None,
        model_config=linear_stack(dimension, dimension),
    )


def halting_config(
    hidden_state_mode: HaltingHiddenStateModeOptions,
) -> StickBreakingConfig:
    gate_config = linear_stack(2, 2)
    gate_config.last_layer_bias_option = LastLayerBiasOptions.DISABLED
    return StickBreakingConfig(
        input_dim=2,
        threshold=0.999,
        dropout_probability=0.0,
        hidden_state_mode=hidden_state_mode,
        halting_gate_config=gate_config,
        min_steps=1,
        ponder_cost_weight=0.01,
    )


@pytest.mark.parametrize("owner", ("layer", "stack", "shared_stack"))
def test_grouped_layer_and_stack_halting_support_backward(owner):
    stack_config = grouped_stack(2, AdaptiveParameterGroupingScopeOptions.ROWS)
    controller_config = halting_config(HaltingHiddenStateModeOptions.RAW)
    if owner == "shared_stack":
        stack_config.shared_halting_config = controller_config
    else:
        stack_config.layer_config.halting_config = controller_config
    if owner == "layer":
        model = Layer(stack_config.layer_config)
    else:
        stack_config.num_layers = 3
        model = LayerStack(stack_config)
    inputs = torch.randn(4, 2, requires_grad=True)

    output = model(LayerState(hidden=inputs))
    loss = output.hidden.square().mean()
    if output.loss is not None:
        loss = loss + output.loss.mean()
    loss.backward()

    assert output.hidden.shape == inputs.shape
    assert torch.isfinite(loss)
    assert torch.isfinite(inputs.grad).all()
    gradients = [
        parameter.grad for parameter in model.parameters() if parameter.grad is not None
    ]
    assert gradients
    assert all(torch.isfinite(gradient).all() for gradient in gradients)


@pytest.mark.parametrize("hidden_state_mode", tuple(HaltingHiddenStateModeOptions))
def test_sequence_grouping_preserves_individually_halted_tokens(hidden_state_mode):
    stack_config = grouped_stack(2, AdaptiveParameterGroupingScopeOptions.SEQUENCE)
    augmentation_config = (
        stack_config.layer_config.layer_model_config.adaptive_augmentation_config
    )
    augmentation_config.grouping_config = SumGroupingConfig(
        scope=AdaptiveParameterGroupingScopeOptions.SEQUENCE,
        chunk_size=5,
        sequence_length=100,
        input_order=AdaptiveParameterInputOrderOptions.BATCH_FIRST,
    )
    model = RecurrentLayer(
        RecurrentLayerConfig(
            recurrent_normalization=NormalizationOptions.LAYER_NORM,
            input_dim=2,
            output_dim=2,
            max_steps=3,
            initial_iterations=3,
            iteration_increment=1,
            forward_calls_before_iteration_increment=100,
            recurrent_layer_norm_position=LayerNormPositionOptions.DISABLED,
            block_config=stack_config,
            gate_config=None,
            residual_config=None,
            halting_config=halting_config(hidden_state_mode),
            memory_config=None,
        )
    ).eval()
    adaptive_layer = model.block_model[0].model
    bias_model = adaptive_layer.adaptive_behaviour.bias_model
    generator = bias_model.model[0].model
    halting_gate = model.pipeline.halting.model.halting_gate_model[0].model
    with torch.no_grad():
        adaptive_layer.weight_params.copy_(torch.eye(2))
        adaptive_layer.bias_params.zero_()
        generator.weight_params.copy_(0.01 * torch.eye(2))
        generator.bias_params.fill_(0.25)
        halting_gate.weight_params.copy_(torch.tensor([[-5.0, 5.0], [0.0, 0.0]]))
    inputs = torch.full((2, 100, 2), -2.0)
    inputs[:, ::5] = 2.0
    inputs.requires_grad_()
    contexts = []
    transitions = []
    candidates = []

    def record_context(_module, arguments, _output):
        contexts.append(arguments[1].detach().clone())

    def record_transition(previous_hidden, output_hidden):
        transitions.append(
            (previous_hidden.detach().clone(), output_hidden.detach().clone())
        )

    def record_candidate(_module, _arguments, output):
        candidates.append(output.hidden.detach().clone())

    context_hook = bias_model.register_forward_hook(record_context)
    candidate_hook = model.block_model.register_forward_hook(record_candidate)
    model.step.set_diagnostic_observer(record_transition)
    try:
        output = model(LayerState(hidden=inputs.reshape(200, 2)))
    finally:
        context_hook.remove()
        candidate_hook.remove()
        model.step.set_diagnostic_observer(None)

    assert output.hidden.shape == (200, 2)
    assert len(contexts) == len(transitions) == len(candidates) == 3
    halted_positions = torch.arange(200) % 5 == 0
    first_output = transitions[0][1]
    for context, (previous_hidden, step_output) in zip(
        contexts, transitions, strict=True
    ):
        expected_context = (
            previous_hidden.reshape(2, 20, 5, 2).sum(dim=2).reshape(40, 2)
        )
        torch.testing.assert_close(context, expected_context)
        torch.testing.assert_close(
            step_output[halted_positions],
            first_output[halted_positions],
            rtol=0,
            atol=0,
        )
    assert not torch.equal(contexts[0], contexts[1])
    assert not torch.equal(
        candidates[1][halted_positions], first_output[halted_positions]
    )
    assert not torch.equal(
        transitions[1][1][~halted_positions], first_output[~halted_positions]
    )
    loss = output.hidden.square().mean() + output.loss.mean()
    loss.backward()
    assert torch.isfinite(loss)
    assert torch.isfinite(inputs.grad).all()
    for component in (generator, halting_gate):
        gradients = [parameter.grad for parameter in component.parameters()]
        assert all(
            gradient is not None and torch.isfinite(gradient).all()
            for gradient in gradients
        )
        assert any(torch.count_nonzero(gradient) for gradient in gradients)


def grouped_encoder_block_config() -> TransformerEncoderBlockLayerConfig:
    attention_config = build_attention_config(
        config_class=SelfAttentionConfig,
        batch_size=2,
        num_heads=2,
        embedding_dim=4,
        target_sequence_length=4,
        source_sequence_length=4,
    )
    attention_config.batch_first_flag = True
    encoder_config = TransformerEncoderLayerConfig(
        embedding_dim=4,
        layer_norm_position=LayerNormPositionOptions.DISABLED,
        dropout_probability=0.0,
        residual_config=None,
        attention_config=attention_config,
        feed_forward_config=FeedForwardConfig(
            input_dim=4,
            output_dim=4,
            stack_config=grouped_stack(
                4,
                AdaptiveParameterGroupingScopeOptions.SEQUENCE,
            ),
        ),
    )
    return TransformerEncoderBlockLayerConfig(
        input_dim=4,
        output_dim=4,
        activation=ActivationOptions.DISABLED,
        layer_norm_position=LayerNormPositionOptions.DISABLED,
        residual_config=None,
        dropout_probability=0.0,
        gate_config=None,
        halting_config=None,
        memory_config=None,
        layer_model_config=encoder_config,
    )


class AdaptiveParameterGroupingBoundaryTests(unittest.TestCase):
    def test_missing_layout_and_capacity_cannot_disambiguate_recurrent_axes(
        self,
    ) -> None:
        hidden = torch.zeros(2, 3, 4)
        with self.assertRaisesRegex(ValueError, "batch_first_flag"):
            RecurrentSlotLayout.resolve_batch_first(hidden, None, None)
        with RecurrentSlotLayout.bind(3, batch_first=True):
            self.assertTrue(RecurrentSlotLayout.resolve_batch_first(hidden, None, None))
        self.assertIsNone(RecurrentSlotLayout.current_batch_first())

    def test_grouping_policy_does_not_expand_the_config_base_interface(self):
        config = grouped_stack(
            2,
            AdaptiveParameterGroupingScopeOptions.ROWS,
        )
        augmentation_config = (
            config.layer_config.layer_model_config.adaptive_augmentation_config
        )

        self.assertFalse(hasattr(config, "capability_paths"))
        self.assertFalse(
            hasattr(
                augmentation_config,
                "adaptive_parameter_grouping_enabled",
            )
        )

    def test_augmentation_config_deepcopy_preserves_grouping_without_aliasing(self):
        original = grouped_stack(
            2,
            AdaptiveParameterGroupingScopeOptions.ROWS,
        )

        cloned = deepcopy(original)
        cloned_augmentation = (
            cloned.layer_config.layer_model_config.adaptive_augmentation_config
        )
        original_augmentation = (
            original.layer_config.layer_model_config.adaptive_augmentation_config
        )

        self.assertIsNot(cloned_augmentation, original_augmentation)
        self.assertEqual(
            cloned_augmentation.grouping_config.scope,
            original_augmentation.grouping_config.scope,
        )
        self.assertEqual(
            cloned_augmentation.grouping_config.group_count,
            original_augmentation.grouping_config.group_count,
        )
        cloned_augmentation.grouping_config = replace(
            cloned_augmentation.grouping_config, group_count=1
        )
        self.assertEqual(original_augmentation.grouping_config.group_count, 2)

    def test_layer_and_shared_stack_controllers_reject_grouping_at_build_time(self):
        grouped_model = grouped_linear_config(
            2,
            AdaptiveParameterGroupingScopeOptions.ROWS,
        )
        layer_config = LayerConfig(
            input_dim=2,
            output_dim=2,
            activation=ActivationOptions.DISABLED,
            layer_norm_position=LayerNormPositionOptions.DISABLED,
            residual_config=None,
            dropout_probability=0.0,
            gate_config=None,
            halting_config=None,
            memory_config=memory_config(2),
            layer_model_config=grouped_model,
        )
        with self.assertRaises(ValueError) as layer_error:
            Layer(layer_config)
        self.assertEqual(
            str(layer_error.exception),
            "LayerConfig cannot combine enabled adaptive parameter grouping with "
            "memory_config: context sharing is restricted inside memory "
            "owners. Found grouping at "
            "LayerConfig.layer_model_config.adaptive_augmentation_config.",
        )

        stack_config = grouped_stack(
            2,
            AdaptiveParameterGroupingScopeOptions.ROWS,
        )
        stack_config.shared_memory_config = memory_config(2)
        with self.assertRaises(ValueError) as stack_error:
            LayerStack(stack_config)
        self.assertEqual(
            str(stack_error.exception),
            "LayerStackConfig cannot combine enabled adaptive parameter grouping "
            "with shared_memory_config: context sharing is restricted inside "
            "memory owners. Found grouping at LayerStackConfig."
            "layer_config.layer_model_config.adaptive_augmentation_config.",
        )

    def test_rank_two_layer_main_and_gate_both_support_explicit_row_grouping(self):
        gate_config = GateConfig(
            gate_dim=2,
            option=LayerGateOptions.ADDITION,
            activation=ActivationOptions.DISABLED,
            model_config=grouped_stack(
                2,
                AdaptiveParameterGroupingScopeOptions.ROWS,
            ),
        )
        model = Layer(
            LayerConfig(
                input_dim=2,
                output_dim=2,
                activation=ActivationOptions.DISABLED,
                layer_norm_position=LayerNormPositionOptions.DISABLED,
                residual_config=None,
                dropout_probability=0.0,
                gate_config=gate_config,
                halting_config=None,
                memory_config=None,
                layer_model_config=grouped_linear_config(
                    2,
                    AdaptiveParameterGroupingScopeOptions.ROWS,
                ),
            )
        )
        generated_context_shapes = []
        hooks = []
        for adaptive_leaf in (
            child
            for child in model.modules()
            if hasattr(child, "adaptive_behaviour")
            and child.adaptive_behaviour is not None
        ):
            hooks.append(
                adaptive_leaf.adaptive_behaviour.bias_model.register_forward_hook(
                    lambda _module, args, _output: generated_context_shapes.append(
                        tuple(args[1].shape)
                    )
                )
            )
        inputs = torch.randn(4, 2, requires_grad=True)

        try:
            output_state = model(
                LayerState(
                    hidden=inputs,
                )
            )
        finally:
            for hook in hooks:
                hook.remove()

        self.assertEqual(tuple(output_state.hidden.shape), (4, 2))
        self.assertEqual(generated_context_shapes, [(2, 2), (2, 2)])
        output_state.hidden.square().mean().backward()
        self.assertTrue(torch.isfinite(inputs.grad).all())

    def test_rank_two_recurrent_block_and_gate_recompute_grouped_contexts_each_step(
        self,
    ) -> None:
        model = RecurrentLayer(
            RecurrentLayerConfig(
                recurrent_normalization=NormalizationOptions.LAYER_NORM,
                input_dim=2,
                output_dim=2,
                max_steps=2,
                initial_iterations=2,
                iteration_increment=1,
                forward_calls_before_iteration_increment=1,
                recurrent_layer_norm_position=LayerNormPositionOptions.DISABLED,
                block_config=grouped_stack(
                    2,
                    AdaptiveParameterGroupingScopeOptions.ROWS,
                ),
                gate_config=GateConfig(
                    gate_dim=2,
                    option=LayerGateOptions.ADDITION,
                    activation=ActivationOptions.DISABLED,
                    model_config=grouped_stack(
                        2,
                        AdaptiveParameterGroupingScopeOptions.ROWS,
                    ),
                ),
                residual_config=None,
                halting_config=None,
                memory_config=None,
            )
        )
        generated_contexts = []
        hooks = []
        for adaptive_leaf in (
            child
            for child in model.modules()
            if hasattr(child, "adaptive_behaviour")
            and child.adaptive_behaviour is not None
        ):
            hooks.append(
                adaptive_leaf.adaptive_behaviour.bias_model.register_forward_hook(
                    lambda _module, args, _output: generated_contexts.append(
                        args[1].detach().clone()
                    )
                )
            )
        inputs = torch.randn(4, 2, requires_grad=True)

        try:
            output_state = model(
                LayerState(
                    hidden=inputs,
                )
            )
        finally:
            for hook in hooks:
                hook.remove()

        self.assertEqual(tuple(output_state.hidden.shape), (4, 2))
        self.assertEqual(len(generated_contexts), 4)
        self.assertTrue(
            all(tuple(context.shape) == (2, 2) for context in generated_contexts)
        )
        output_state.hidden.square().mean().backward()
        self.assertTrue(torch.isfinite(inputs.grad).all())

    def test_outer_recurrent_transformer_controller_closes_fresh_layout_bypass(self):
        config = RecurrentLayerConfig(
            recurrent_normalization=NormalizationOptions.LAYER_NORM,
            input_dim=4,
            output_dim=4,
            max_steps=2,
            initial_iterations=2,
            iteration_increment=1,
            forward_calls_before_iteration_increment=1,
            recurrent_layer_norm_position=LayerNormPositionOptions.DISABLED,
            block_config=grouped_encoder_block_config(),
            gate_config=None,
            residual_config=None,
            halting_config=None,
            memory_config=memory_config(4),
        )

        with self.assertRaisesRegex(
            ValueError,
            "RecurrentLayerConfig cannot combine enabled adaptive parameter grouping",
        ):
            RecurrentLayer(config)

    def test_reasoning_variants_reject_grouping_with_recurrent_memory(self):
        block_config = grouped_encoder_block_config()
        configs = (
            TinyRecursiveModelRecurrentConfig(
                recurrent_layer_norm_position=LayerNormPositionOptions.DISABLED,
                recurrent_normalization=NormalizationOptions.LAYER_NORM,
                input_dim=4,
                output_dim=4,
                block_config=block_config,
                latent_updates_per_answer_update=1,
                answer_update_count=1,
                initial_iterations=1,
                iteration_increment=1,
                forward_calls_before_iteration_increment=1,
                initialization_standard_deviation=0.0,
                memory_config=memory_config(4),
            ),
            HierarchicalReasoningModelRecurrentConfig(
                recurrent_layer_norm_position=LayerNormPositionOptions.DISABLED,
                recurrent_normalization=NormalizationOptions.LAYER_NORM,
                input_dim=4,
                output_dim=4,
                high_block_config=block_config,
                low_block_config=block_config,
                high_cycles=1,
                initial_iterations=1,
                iteration_increment=1,
                forward_calls_before_iteration_increment=1,
                low_cycles=1,
                initialization_standard_deviation=0.0,
                memory_config=memory_config(4),
            ),
        )

        for config in configs:
            with (
                self.subTest(config_type=type(config).__name__),
                self.assertRaisesRegex(
                    ValueError,
                    f"{type(config).__name__} cannot combine enabled adaptive "
                    "parameter grouping",
                ),
            ):
                config.build()

    def test_outer_transformer_rank_three_gate_rejects_grouped_adaptive_leaf(self):
        block_config = grouped_encoder_block_config()
        block_config.gate_config = GateConfig(
            gate_dim=4,
            option=LayerGateOptions.ADDITION,
            activation=ActivationOptions.DISABLED,
            model_config=grouped_stack(
                4,
                AdaptiveParameterGroupingScopeOptions.ROWS,
            ),
        )
        stack_config = LayerStackConfig(
            input_dim=4,
            hidden_dim=4,
            output_dim=4,
            num_layers=1,
            last_layer_bias_option=LastLayerBiasOptions.DEFAULT,
            apply_output_postprocessing_flag=False,
            shared_gate_config=None,
            shared_halting_config=None,
            shared_memory_config=None,
            layer_config=block_config,
        )

        with self.assertRaisesRegex(ValueError, "outer Transformer gate"):
            Transformer(
                TransformerConfig(
                    encoder_stack_config=stack_config,
                    decoder_stack_config=None,
                )
            )

    def test_outer_transformer_scan_reaches_a_nested_generic_layer_gate(self):
        nested_layer_config = LayerConfig(
            input_dim=4,
            output_dim=4,
            activation=ActivationOptions.DISABLED,
            layer_norm_position=LayerNormPositionOptions.DISABLED,
            residual_config=None,
            dropout_probability=0.0,
            gate_config=GateConfig(
                gate_dim=4,
                option=LayerGateOptions.ADDITION,
                activation=ActivationOptions.DISABLED,
                model_config=grouped_stack(
                    4,
                    AdaptiveParameterGroupingScopeOptions.ROWS,
                ),
            ),
            halting_config=None,
            memory_config=None,
            layer_model_config=LinearLayerConfig(
                input_dim=4,
                output_dim=4,
                bias_flag=False,
            ),
        )
        stack_config = linear_stack(4, 4)
        stack_config.layer_config.layer_model_config = nested_layer_config

        with self.assertRaisesRegex(
            ValueError,
            r"TransformerConfig\.encoder_stack_config\.layer_config\."
            r"layer_model_config\.gate_config",
        ):
            Transformer(
                TransformerConfig(
                    encoder_stack_config=stack_config,
                    decoder_stack_config=None,
                )
            )

    def test_outer_transformer_scan_accepts_a_non_grouped_shared_gate(self):
        stack_config = linear_stack(4, 4)
        stack_config.shared_gate_config = GateConfig(
            gate_dim=4,
            option=LayerGateOptions.ADDITION,
            activation=ActivationOptions.DISABLED,
            model_config=linear_stack(4, 4),
        )
        model = Transformer(
            TransformerConfig(
                encoder_stack_config=stack_config,
                decoder_stack_config=None,
            )
        )
        source = torch.randn(2, 3, 4)

        output, loss = model(source_token_embeddings=source)

        self.assertEqual(output.shape, source.shape)
        self.assertEqual(loss.item(), 0.0)

    def test_outer_transformer_gate_scan_traverses_both_hierarchical_reasoning_model_transitions(
        self,
    ):
        block_config = grouped_encoder_block_config()
        block_config.gate_config = GateConfig(
            gate_dim=4,
            option=LayerGateOptions.ADDITION,
            activation=ActivationOptions.DISABLED,
            model_config=grouped_stack(
                4,
                AdaptiveParameterGroupingScopeOptions.ROWS,
            ),
        )
        transition_config = LayerStackConfig(
            input_dim=4,
            hidden_dim=4,
            output_dim=4,
            num_layers=1,
            last_layer_bias_option=LastLayerBiasOptions.DEFAULT,
            apply_output_postprocessing_flag=False,
            shared_gate_config=None,
            shared_halting_config=None,
            shared_memory_config=None,
            layer_config=block_config,
        )
        recurrent = HierarchicalReasoningModelRecurrentConfig(
            recurrent_layer_norm_position=LayerNormPositionOptions.DISABLED,
            recurrent_normalization=NormalizationOptions.LAYER_NORM,
            input_dim=4,
            output_dim=4,
            high_block_config=transition_config,
            low_block_config=deepcopy(transition_config),
            high_cycles=1,
            initial_iterations=1,
            iteration_increment=1,
            forward_calls_before_iteration_increment=1,
            low_cycles=1,
            initialization_standard_deviation=0.0,
        )

        with self.assertRaisesRegex(ValueError, "outer Transformer gate"):
            Transformer(
                TransformerConfig(
                    encoder_stack_config=recurrent,
                    decoder_stack_config=None,
                )
            )

    def test_transformer_grouping_scan_does_not_mask_missing_layer_config(self):
        stack_config = LayerStackConfig(
            input_dim=4,
            hidden_dim=4,
            output_dim=4,
            num_layers=1,
            last_layer_bias_option=LastLayerBiasOptions.DEFAULT,
            apply_output_postprocessing_flag=False,
            shared_gate_config=None,
            shared_halting_config=None,
            shared_memory_config=None,
            layer_config=None,
        )

        with self.assertRaisesRegex(ValueError, "layer_config is required"):
            Transformer(
                TransformerConfig(
                    encoder_stack_config=stack_config,
                    decoder_stack_config=None,
                )
            )

    def test_transformer_grouping_scan_does_not_mask_missing_layer_model_config(self):
        direct_missing_model = linear_stack(4, 4)
        direct_missing_model.layer_config.layer_model_config = None

        nested_layer_config = deepcopy(linear_stack(4, 4).layer_config)
        nested_layer_config.layer_model_config = None
        nested_missing_model = linear_stack(4, 4)
        nested_missing_model.layer_config.layer_model_config = nested_layer_config

        for stack_config in (direct_missing_model, nested_missing_model):
            with (
                self.subTest(nested=stack_config is nested_missing_model),
                self.assertRaisesRegex(
                    ValueError,
                    r"^layer_model_config is required, Layer needs it to build the model$",
                ),
            ):
                Transformer(
                    TransformerConfig(
                        encoder_stack_config=stack_config,
                        decoder_stack_config=None,
                    )
                )

    def test_routed_expert_config_reports_first_grouping_through_cycles(self):
        first_grouping = grouped_linear_config(
            2,
            AdaptiveParameterGroupingScopeOptions.ROWS,
        ).adaptive_augmentation_config
        second_grouping = grouped_linear_config(
            2,
            AdaptiveParameterGroupingScopeOptions.SEQUENCE,
        ).adaptive_augmentation_config
        nested: dict[str, object] = {}
        nested["cycle"] = nested
        nested["matches"] = [first_grouping, second_grouping]
        expert_model_config = linear_stack(2, 2)
        expert_model_config.layer_config.layer_model_config = _NestedConfig(
            nested=nested,
        )
        config = SparseTopKMixtureOfExpertsConfig(
            input_dim=2,
            output_dim=2,
            top_k=1,
            num_experts=2,
            capacity_factor=0.0,
            dropped_token_behavior=DroppedTokenOptions.ZEROS,
            compute_expert_mixture_flag=True,
            weighted_parameters_flag=True,
            weighting_position_option=(ExpertWeightingPositionOptions.AFTER_EXPERTS),
            routing_initialization_mode=RoutingInitializationMode.DISABLED,
            sampler_config=None,
            expert_model_config=expert_model_config,
        )
        traversal = AdaptiveGroupingTraversal(config, root="mixture")
        self.assertEqual(list(traversal.configs(direct_only=True)), [])
        self.assertEqual(
            [leaf for _, leaf in traversal.configs()],
            [first_grouping, second_grouping],
        )
        rng_state = torch.random.get_rng_state()

        with self.assertRaises(ValueError) as error:
            config.build()
        self.assertEqual(
            str(error.exception),
            "Routed expert adaptive grouping requires ROWS with chunk_size; "
            "fixed-count and SEQUENCE grouping are unsupported. Found grouping at "
            "MixtureOfExpertsConfig.expert_model_config.layer_config."
            "layer_model_config.nested['matches'][0].",
        )
        self.assertTrue(torch.equal(torch.random.get_rng_state(), rng_state))

    def test_mixer_attention_groups_channel_rows_within_each_sample(self):
        tokens = torch.arange(1, 25, dtype=torch.float32).reshape(2, 3, 4)
        pair_sums = tokens[..., ::2] + tokens[..., 1::2]
        expected = pair_sums.repeat_interleave(2, dim=-1)

        for batch_first in (True, False):
            with self.subTest(batch_first=batch_first):
                mixer = MixerAttentionConfig(
                    embedding_dim=4,
                    sequence_length=3,
                    batch_first_flag=batch_first,
                    mixing_model_config=grouped_stack(
                        3,
                        AdaptiveParameterGroupingScopeOptions.SEQUENCE,
                    ),
                ).build()
                adaptive_layer = mixer.processor.mixing_model[0].model
                generator = adaptive_layer.adaptive_behaviour.bias_model.model[0].model
                with torch.no_grad():
                    adaptive_layer.weight_params.zero_()
                    adaptive_layer.bias_params.zero_()
                    generator.weight_params.copy_(torch.eye(3))
                    generator.bias_params.zero_()

                inputs = tokens if batch_first else tokens.transpose(0, 1)
                mixed, _, _ = mixer(inputs, inputs, inputs)
                expected_output = expected if batch_first else expected.transpose(0, 1)
                torch.testing.assert_close(mixed, expected_output)

    def test_mixer_attention_validates_grouping_against_channel_rows(self):
        config = MixerAttentionConfig(
            embedding_dim=2,
            sequence_length=4,
            batch_first_flag=True,
            mixing_model_config=grouped_stack(
                4,
                AdaptiveParameterGroupingScopeOptions.SEQUENCE,
            ),
        )

        with self.assertRaisesRegex(
            ValueError,
            "sequence_length=4 does not match actual sequence length 2",
        ):
            config.build()

    def test_outer_grouping_scan_does_not_mask_a_malformed_adaptive_config(self):
        mixing_model_config = grouped_stack(
            4,
            AdaptiveParameterGroupingScopeOptions.ROWS,
        )
        adaptive_linear_config = mixing_model_config.layer_config.layer_model_config
        adaptive_linear_config.adaptive_augmentation_config = LinearLayerConfig(
            input_dim=4,
            output_dim=4,
            bias_flag=True,
        )
        config = MixerAttentionConfig(
            embedding_dim=2,
            sequence_length=4,
            batch_first_flag=True,
            mixing_model_config=mixing_model_config,
        )

        with self.assertRaisesRegex(
            TypeError,
            "adaptive_augmentation_config must be AdaptiveParameterAugmentationConfig",
        ):
            config.build()

    def test_mixture_attention_rejects_grouping_before_router_construction(self):
        config = build_attention_config(
            config_class=SparseTopKAttentionConfig,
            batch_size=2,
            num_heads=2,
            embedding_dim=4,
            target_sequence_length=4,
            source_sequence_length=4,
            use_kv_expert_models_flag=False,
            experts_top_k=1,
            experts_num_experts=2,
        )
        config.projection_model_config = grouped_stack(
            4,
            AdaptiveParameterGroupingScopeOptions.SEQUENCE,
        )

        with self.assertRaisesRegex(
            ValueError,
            "input_order must be SEQUENCE_FIRST",
        ):
            config.build()

    def test_mixture_attention_reports_first_grouping_inside_experts_config(self):
        config = build_attention_config(
            config_class=SparseTopKAttentionConfig,
            batch_size=2,
            num_heads=2,
            embedding_dim=4,
            target_sequence_length=4,
            source_sequence_length=4,
            use_kv_expert_models_flag=False,
            experts_top_k=1,
            experts_num_experts=2,
        )
        first_grouping = grouped_linear_config(
            4,
            AdaptiveParameterGroupingScopeOptions.ROWS,
        ).adaptive_augmentation_config
        second_grouping = grouped_linear_config(
            4,
            AdaptiveParameterGroupingScopeOptions.SEQUENCE,
        ).adaptive_augmentation_config
        config.experts_config.expert_model_config.layer_config.layer_model_config = (
            _NestedConfig(nested={"matches": [first_grouping, second_grouping]})
        )
        rng_state = torch.random.get_rng_state().clone()

        with self.assertRaises(ValueError) as caught:
            config.build()

        self.assertEqual(
            str(caught.exception),
            "Routed expert adaptive grouping requires ROWS with chunk_size; "
            "fixed-count and SEQUENCE grouping are unsupported. Found grouping at "
            "SparseTopKAttentionConfig.experts_config."
            "expert_model_config.layer_config.layer_model_config.nested"
            "['matches'][0].",
        )
        self.assertTrue(torch.equal(torch.random.get_rng_state(), rng_state))


if __name__ == "__main__":
    unittest.main()


@pytest.mark.parametrize("reduce,top_k", [(False, 2), (True, 2), (False, 1)])
def test_expert_expansion_is_checked_before_grouped_downstream_gate(reduce, top_k):
    options = dict(
        input_dim=2,
        output_dim=2,
        num_experts=2,
        compute_expert_mixture_flag=reduce,
        weighted_parameters_flag=True,
        weighting_position_option=ExpertWeightingPositionOptions.AFTER_EXPERTS,
        routing_initialization_mode=RoutingInitializationMode.DISABLED,
        sampler_config=None,
        expert_model_config=linear_stack(2, 2),
    )
    if top_k == 2:
        expert_config = DenseMixtureOfExpertsConfig(**options)
    else:
        expert_config = SparseTopKMixtureOfExpertsConfig(
            top_k=top_k, capacity_factor=0.0, **options
        )
    config = MixtureOfExpertsLayerConfig(
        input_dim=2,
        output_dim=2,
        activation=ActivationOptions.DISABLED,
        layer_norm_position=LayerNormPositionOptions.DISABLED,
        residual_config=None,
        dropout_probability=0.0,
        halting_config=None,
        memory_config=None,
        gate_config=GateConfig(
            gate_dim=2,
            option=LayerGateOptions.ADDITION,
            activation=ActivationOptions.DISABLED,
            model_config=grouped_stack(2, AdaptiveParameterGroupingScopeOptions.ROWS),
        ),
        layer_model_config=expert_config,
    )
    before = torch.get_rng_state().clone()
    if not reduce and top_k > 1:
        with pytest.raises(ValueError, match="unreduced expert rows"):
            config.build()
        torch.testing.assert_close(torch.get_rng_state(), before)
        return
    from emperor.experts import MixtureOfExpertsLayerState

    model = config.build()
    inputs = torch.randn(4, 2, requires_grad=True)
    probabilities = torch.ones(4, top_k) if top_k > 1 else torch.ones(4)
    indices = None if top_k == 2 else torch.tensor([0, 1, 0, 1])
    result = model(
        MixtureOfExpertsLayerState(
            hidden=inputs, probabilities=probabilities, indices=indices
        )
    )
    assert result.hidden.shape == inputs.shape
    result.hidden.square().sum().backward()
    assert torch.isfinite(inputs.grad).all()
