import hashlib
import unittest
from dataclasses import dataclass, fields

import torch

from emperor.attention import (
    AttentionMonitorCallback,
    IndependentAttentionConfig,
    MixerAttentionConfig,
    SelfAttentionConfig,
    SparseTopKAttentionConfig,
)
from emperor.attention._base import MultiHeadAttentionAbstract
from emperor.attention._variants.mixer.layer import MixerAttention
from emperor.attention._variants.mixer.processing import MixerProcessor
from emperor.attention._variants.mixer.validation import MixerAttentionValidator
from emperor.config import ConfigBase, optional_field
from emperor.experts import (
    DroppedTokenOptions,
    ExpertWeightingPositionOptions,
    MixtureOfExpertsLayerConfig,
    MixtureOfExpertsModelConfig,
    RoutingInitializationMode,
    SparseTopKMixtureOfExpertsConfig,
)
from emperor.layers import (
    ActivationOptions,
    HierarchicalReasoningModelRecurrentConfig,
    LastLayerBiasOptions,
    LayerConfig,
    LayerNormPositionOptions,
    LayerStackConfig,
    LayerState,
    NormalizationOptions,
    RecurrentLayer,
    RecurrentLayerConfig,
)
from emperor.linears import LinearLayerConfig
from emperor.nn import Module
from emperor.sampler import RouterConfig, SamplerConfig
from emperor.transformer import (
    FeedForward,
    FeedForwardConfig,
    TransformerDecoderLayer,
    TransformerDecoderLayerConfig,
    TransformerEncoderLayer,
    TransformerEncoderLayerConfig,
)
from support.attention import build_attention_config


def _linear_stack(
    input_dim: int,
    output_dim: int,
    *,
    hidden_dim: int | None = None,
    num_layers: int = 1,
) -> LayerStackConfig:
    return LayerStackConfig(
        input_dim=input_dim,
        hidden_dim=input_dim if hidden_dim is None else hidden_dim,
        output_dim=output_dim,
        num_layers=num_layers,
        apply_output_postprocessing_flag=False,
        last_layer_bias_option=LastLayerBiasOptions.DEFAULT,
        shared_gate_config=None,
        shared_halting_config=None,
        shared_memory_config=None,
        layer_config=LayerConfig(
            activation=ActivationOptions.DISABLED,
            residual_config=None,
            dropout_probability=0.0,
            layer_norm_position=LayerNormPositionOptions.DISABLED,
            gate_config=None,
            halting_config=None,
            memory_config=None,
            layer_model_config=LinearLayerConfig(bias_flag=True),
        ),
    )


def _recurrent_stack(sequence_length: int, *, max_steps: int = 2):
    return RecurrentLayerConfig(
        recurrent_normalization=NormalizationOptions.LAYER_NORM,
        input_dim=sequence_length,
        output_dim=sequence_length,
        max_steps=max_steps,
        initial_iterations=max_steps,
        iteration_increment=1,
        forward_calls_before_iteration_increment=1,
        recurrent_layer_norm_position=LayerNormPositionOptions.DISABLED,
        block_config=_linear_stack(sequence_length, sequence_length),
        gate_config=None,
        residual_config=None,
        halting_config=None,
        memory_config=None,
    )


def _mixer_config(
    *,
    embedding_dim: int = 4,
    sequence_length: int = 3,
    batch_first_flag: bool = True,
    mixing_model_config: (
        LayerStackConfig | MixtureOfExpertsModelConfig | RecurrentLayerConfig | None
    ) = None,
) -> MixerAttentionConfig:
    if mixing_model_config is None:
        mixing_model_config = _linear_stack(sequence_length, sequence_length)
    return MixerAttentionConfig(
        embedding_dim=embedding_dim,
        sequence_length=sequence_length,
        batch_first_flag=batch_first_flag,
        mixing_model_config=mixing_model_config,
    )


def _feed_forward_config(embedding_dim: int) -> FeedForwardConfig:
    return FeedForwardConfig(
        input_dim=embedding_dim,
        output_dim=embedding_dim,
        stack_config=_linear_stack(embedding_dim, embedding_dim),
    )


def _mixture_mixing_config(
    *,
    configured_dim: int = 7,
    auxiliary_loss_weight: float = 0.0,
) -> MixtureOfExpertsModelConfig:
    num_experts = 3
    top_k = 2
    sampler_config = SamplerConfig(
        top_k=top_k,
        threshold=0.0,
        filter_above_threshold=False,
        num_topk_samples=0,
        normalize_probabilities_flag=True,
        noisy_topk_flag=False,
        num_experts=num_experts,
        coefficient_of_variation_loss_weight=0.0,
        switch_loss_weight=auxiliary_loss_weight,
        zero_centred_loss_weight=0.0,
        mutual_information_loss_weight=0.0,
        router_config=RouterConfig(
            input_dim=configured_dim,
            num_experts=num_experts,
            noisy_topk_flag=False,
            model_config=_linear_stack(configured_dim, num_experts),
        ),
    )
    mixture_config = SparseTopKMixtureOfExpertsConfig(
        input_dim=configured_dim,
        output_dim=configured_dim,
        top_k=top_k,
        num_experts=num_experts,
        capacity_factor=0.0,
        dropped_token_behavior=DroppedTokenOptions.IDENTITY,
        compute_expert_mixture_flag=True,
        weighted_parameters_flag=True,
        weighting_position_option=ExpertWeightingPositionOptions.AFTER_EXPERTS,
        routing_initialization_mode=RoutingInitializationMode.LAYER,
        sampler_config=sampler_config,
        expert_model_config=_linear_stack(configured_dim, configured_dim),
    )
    stack_config = LayerStackConfig(
        input_dim=configured_dim,
        hidden_dim=configured_dim,
        output_dim=configured_dim,
        num_layers=1,
        apply_output_postprocessing_flag=False,
        last_layer_bias_option=LastLayerBiasOptions.DEFAULT,
        shared_gate_config=None,
        shared_halting_config=None,
        shared_memory_config=None,
        layer_config=MixtureOfExpertsLayerConfig(
            activation=ActivationOptions.DISABLED,
            residual_config=None,
            dropout_probability=0.0,
            layer_norm_position=LayerNormPositionOptions.DISABLED,
            gate_config=None,
            halting_config=None,
            memory_config=None,
            layer_model_config=mixture_config,
        ),
    )
    return MixtureOfExpertsModelConfig(
        input_dim=configured_dim,
        output_dim=configured_dim,
        stack_config=stack_config,
    )


def _cross_attention_config(
    *,
    embedding_dim: int,
    batch_size: int,
    target_sequence_length: int,
    source_sequence_length: int,
) -> IndependentAttentionConfig:
    config = build_attention_config(
        config_class=IndependentAttentionConfig,
        batch_size=batch_size,
        num_heads=2,
        embedding_dim=embedding_dim,
        target_sequence_length=target_sequence_length,
        source_sequence_length=source_sequence_length,
    )
    config.batch_first_flag = True
    return config


def _set_linear_parameters(
    model: MixerAttention,
    weight: torch.Tensor,
    bias: torch.Tensor,
) -> None:
    linear = model.processor.mixing_model.layers[0].model
    with torch.no_grad():
        linear.weight_params.copy_(weight)
        linear.bias_params.copy_(bias)


def _direct_token_axis_reference(
    values: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    *,
    batch_first_flag: bool,
) -> torch.Tensor:
    sequence_axis = 1 if batch_first_flag else 0
    token_vectors = values.movedim(sequence_axis, -1)
    leading_shape = token_vectors.shape[:-1]
    flattened = token_vectors.reshape(-1, token_vectors.size(-1))
    mixed = flattened @ weight + bias
    return mixed.reshape(*leading_shape, token_vectors.size(-1)).movedim(
        -1,
        sequence_axis,
    )


@dataclass
class _LossBlockConfig(ConfigBase):
    input_dim: int | None = optional_field("Input feature dimension.")
    output_dim: int | None = optional_field("Output feature dimension.")

    def _registry_owner(self) -> type:
        return _LossBlock


class _LossBlock(Module):
    def __init__(
        self,
        cfg: _LossBlockConfig,
        overrides: _LossBlockConfig | None = None,
    ) -> None:
        super().__init__()
        self.cfg = self._override_config(cfg, overrides)

    def forward(self, state: LayerState) -> LayerState:
        contribution = state.hidden.new_tensor(0.25)
        state.hidden = state.hidden + 1.0
        state.loss = contribution if state.loss is None else state.loss + contribution
        return state


class _WrongShapeModel(torch.nn.Module):
    def forward_sequence(self, hidden: torch.Tensor) -> LayerState:
        return LayerState(hidden=hidden[..., :-1])


class _InvalidNestedResultModel(torch.nn.Module):
    def __init__(self, failure: str) -> None:
        super().__init__()
        self.failure = failure

    def forward_sequence(self, hidden: torch.Tensor):
        state = LayerState(hidden=hidden)
        if self.failure == "state":
            return state.hidden
        if self.failure == "hidden":
            state.hidden = object()
        elif self.failure == "dtype":
            state.hidden = state.hidden.to(dtype=torch.float64)
        elif self.failure == "device":
            state.hidden = torch.empty_like(state.hidden, device="meta")
        return state


class _MonitorHost(torch.nn.Module):
    def __init__(self, attention: MixerAttention) -> None:
        super().__init__()
        self.attention = attention
        self.global_step = 0
        self.logger = None
        self.logged: dict[str, torch.Tensor] = {}

    def log(self, name: str, value: torch.Tensor) -> None:
        self.logged[name] = value


class TestMixerAttention(unittest.TestCase):
    def test_config_has_no_causal_attention_flag(self):
        self.assertNotIn(
            "causal_attention_mask_flag",
            {field.name for field in fields(MixerAttentionConfig)},
        )

    def test_config_builds_registered_attention_variant_and_exact_inner_dims(self):
        config = _mixer_config(sequence_length=3)

        model = config.build()

        self.assertIsInstance(model, MixerAttention)
        self.assertIsInstance(model, Module)
        self.assertNotIsInstance(model, MultiHeadAttentionAbstract)
        self.assertIs(MixerAttention.__base__, Module)
        self.assertIs(config._registry_owner(), MixerAttention)
        self.assertEqual(model.processor.mixing_model.input_dim, 3)
        self.assertEqual(model.processor.mixing_model.output_dim, 3)
        self.assertIsInstance(model.processor, MixerProcessor)
        self.assertIsInstance(model.processor, Module)
        self.assertIs(model.processor.cfg, model.cfg)

    def test_processor_owns_the_mixer_and_its_seeded_state(self):
        with torch.random.fork_rng():
            torch.manual_seed(1501)
            model = _mixer_config(embedding_dim=2, sequence_length=3).build()
            rng_digest = hashlib.sha256(
                torch.random.get_rng_state().numpy().tobytes()
            ).hexdigest()

        owners = [
            path
            for path, child in model.named_modules(remove_duplicate=False)
            if child is model.processor.mixing_model
        ]
        self.assertEqual(owners, ["processor.mixing_model"])
        expected_state_topology = (
            (
                "processor.mixing_model.layers.0.model.weight_params",
                (3, 3),
                torch.float32,
            ),
            (
                "processor.mixing_model.layers.0.model.bias_params",
                (3,),
                torch.float32,
            ),
        )
        self.assertEqual(
            tuple(
                (name, tuple(parameter.shape), parameter.dtype)
                for name, parameter in model.named_parameters()
            ),
            expected_state_topology,
        )
        self.assertEqual(tuple(model.named_buffers()), ())
        self.assertEqual(
            tuple(
                (name, tuple(value.shape), value.dtype)
                for name, value in model.state_dict().items()
            ),
            expected_state_topology,
        )
        self.assertEqual(
            rng_digest,
            "93a4e3e6d1d4e9801db1130f979631d567d712187ffdbbfb0a6779324a13374c",
        )

    def test_batch_and_sequence_first_match_direct_token_axis_reference(self):
        weight = torch.tensor(
            [
                [1.0, 0.5, -0.25],
                [-0.5, 2.0, 0.75],
                [0.25, -1.0, 1.5],
            ]
        )
        bias = torch.tensor([0.2, -0.3, 0.4])
        batch_first_values = torch.tensor(
            [
                [[1.0, 10.0], [2.0, 20.0], [3.0, 30.0]],
                [[4.0, 40.0], [5.0, 50.0], [6.0, 60.0]],
            ]
        )
        batch_model = _mixer_config(embedding_dim=2).build()
        sequence_model = _mixer_config(
            embedding_dim=2,
            batch_first_flag=False,
        ).build()
        _set_linear_parameters(batch_model, weight, bias)
        sequence_model.load_state_dict(batch_model.state_dict(), strict=True)

        batch_output, batch_weights, batch_loss = batch_model(
            batch_first_values,
            batch_first_values,
            batch_first_values,
        )
        sequence_values = batch_first_values.transpose(0, 1)
        sequence_output, sequence_weights, sequence_loss = sequence_model(
            sequence_values,
            sequence_values,
            sequence_values,
        )

        expected = _direct_token_axis_reference(
            batch_first_values,
            weight,
            bias,
            batch_first_flag=True,
        )
        torch.testing.assert_close(batch_output, expected)
        torch.testing.assert_close(sequence_output.transpose(0, 1), expected)
        self.assertIsNone(batch_weights)
        self.assertIsNone(sequence_weights)
        self.assertIsNone(batch_loss)
        self.assertIsNone(sequence_loss)

    def test_flattens_batch_and_channels_and_shares_model_without_batch_leakage(self):
        model = _mixer_config(embedding_dim=2).build()
        values = torch.tensor(
            [
                [[1.0, 1.0], [2.0, 2.0], [3.0, 3.0]],
                [[4.0, 4.0], [5.0, 5.0], [6.0, 6.0]],
            ]
        )
        captured_inputs: list[torch.Tensor] = []

        def capture_flattened_input(_module, args) -> None:
            captured_inputs.append(args[0].hidden.detach().clone())

        handle = model.processor.mixing_model.register_forward_pre_hook(
            capture_flattened_input
        )
        output, _, _ = model(values, values, values)
        handle.remove()

        expected_flattened = values.movedim(1, -1).reshape(4, 3)
        torch.testing.assert_close(captured_inputs[0], expected_flattened)
        torch.testing.assert_close(output[..., 0], output[..., 1])

        changed = values.clone()
        changed[0] += 100.0
        changed_output, _, _ = model(changed, changed, changed)
        torch.testing.assert_close(changed_output[1], output[1])
        self.assertFalse(torch.allclose(changed_output[0], output[0]))

    def test_non_contiguous_input_preserves_shape_dtype_device_and_gradients(self):
        model = _mixer_config(embedding_dim=2).build().to(dtype=torch.float64)
        contiguous_source = torch.randn(2, 2, 3, dtype=torch.float64)
        values = contiguous_source.transpose(1, 2).requires_grad_()
        self.assertFalse(values.is_contiguous())
        linear = model.processor.mixing_model.layers[0].model

        output, weights, loss = model(values, values, values)
        output.square().sum().backward()

        self.assertEqual(output.shape, values.shape)
        self.assertEqual(output.dtype, values.dtype)
        self.assertEqual(output.device, values.device)
        self.assertIsNone(weights)
        self.assertIsNone(loss)
        self.assertIsNotNone(values.grad)
        self.assertTrue(torch.isfinite(values.grad).all())
        self.assertGreater(torch.count_nonzero(values.grad).item(), 0)
        self.assertIsNotNone(linear.weight_params.grad)
        self.assertGreater(torch.count_nonzero(linear.weight_params.grad).item(), 0)

    def test_state_dict_loads_strictly_and_preserves_outputs(self):
        torch.manual_seed(112)
        source = _mixer_config().build().eval()
        restored = _mixer_config().build().eval()
        values = torch.randn(2, 3, 4)

        restored.load_state_dict(source.state_dict(), strict=True)
        source_output, _, _ = source(values, values, values)
        restored_output, _, _ = restored(values, values, values)

        torch.testing.assert_close(restored_output, source_output)

    def test_recurrent_mixing_reuses_one_model_for_each_step(self):
        model = _mixer_config(
            embedding_dim=2,
            mixing_model_config=_recurrent_stack(3),
        ).build()
        self.assertIsInstance(model.processor.mixing_model, RecurrentLayer)
        weight = torch.diag(torch.tensor([0.5, 1.5, 2.0]))
        linear = model.processor.mixing_model.block_model.layers[0].model
        with torch.no_grad():
            linear.weight_params.copy_(weight)
            linear.bias_params.zero_()
        values = torch.tensor([[[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]])

        output, _, loss = model(values, values, values)

        expected = _direct_token_axis_reference(
            _direct_token_axis_reference(
                values,
                weight,
                torch.zeros(3),
                batch_first_flag=True,
            ),
            weight,
            torch.zeros(3),
            batch_first_flag=True,
        )
        torch.testing.assert_close(output, expected)
        self.assertIsNone(loss)

    def test_recurrent_layer_state_auxiliary_loss_is_returned_unchanged(self):
        recurrent_config = RecurrentLayerConfig(
            recurrent_normalization=NormalizationOptions.LAYER_NORM,
            input_dim=3,
            output_dim=3,
            max_steps=2,
            initial_iterations=2,
            iteration_increment=1,
            forward_calls_before_iteration_increment=1,
            recurrent_layer_norm_position=LayerNormPositionOptions.DISABLED,
            block_config=_LossBlockConfig(input_dim=3, output_dim=3),
            gate_config=None,
            residual_config=None,
            halting_config=None,
            memory_config=None,
        )
        model = _mixer_config(
            embedding_dim=2,
            mixing_model_config=recurrent_config,
        ).build()
        values = torch.zeros(1, 3, 2)

        output, weights, loss = model(values, values, values)

        torch.testing.assert_close(output, torch.full_like(values, 2.0))
        torch.testing.assert_close(loss, torch.tensor(0.5))
        self.assertIsNone(weights)

    def test_direct_mixture_of_experts_is_exact_routed_and_differentiable(self):
        supplied = _mixture_mixing_config(configured_dim=7)
        model = _mixer_config(
            embedding_dim=2,
            sequence_length=3,
            mixing_model_config=supplied,
        ).build()
        values = torch.randn(2, 3, 2, requires_grad=True)

        routed_rows = []

        def capture_rows(_module, args):
            routed_rows.append(args[0].hidden.detach().clone())

        with model.processor.mixing_model.register_forward_pre_hook(capture_rows):
            output, weights, loss = model(values, values, values)
        output.square().mean().backward()

        self.assertEqual(len(routed_rows), 1)
        torch.testing.assert_close(routed_rows[0], values.transpose(1, 2).reshape(4, 3))
        self.assertEqual(output.shape, values.shape)
        self.assertIsNone(weights)
        torch.testing.assert_close(loss, torch.zeros_like(loss))
        self.assertEqual(model.processor.mixing_model.input_dim, 3)
        self.assertEqual(model.processor.mixing_model.output_dim, 3)
        self.assertEqual(model.processor.mixing_model.expert_stack.input_dim, 3)
        self.assertEqual(model.processor.mixing_model.expert_stack.output_dim, 3)
        self.assertEqual((supplied.input_dim, supplied.output_dim), (7, 7))
        self.assertIsNotNone(values.grad)
        self.assertGreater(values.grad.abs().sum().item(), 0.0)

        routed_gradients = [
            parameter.grad
            for name, parameter in model.named_parameters()
            if "router" in name and parameter.grad is not None
        ]
        expert_gradients = [
            parameter.grad
            for name, parameter in model.named_parameters()
            if "expert_modules" in name and parameter.grad is not None
        ]
        self.assertTrue(routed_gradients)
        self.assertTrue(expert_gradients)
        self.assertTrue(any(gradient.abs().sum() > 0 for gradient in routed_gradients))
        self.assertTrue(any(gradient.abs().sum() > 0 for gradient in expert_gradients))

    def test_direct_mixture_propagates_auxiliary_loss_and_loads_strictly(self):
        config = _mixer_config(
            embedding_dim=2,
            sequence_length=3,
            mixing_model_config=_mixture_mixing_config(
                configured_dim=11,
                auxiliary_loss_weight=0.1,
            ),
        )
        source = config.build().eval()
        restored = config.build().eval()
        values = torch.randn(2, 3, 2)

        source_output, _, source_loss = source(values, values, values)
        incompatible = restored.load_state_dict(source.state_dict(), strict=True)
        restored_output, _, restored_loss = restored(values, values, values)

        self.assertEqual(incompatible.missing_keys, [])
        self.assertEqual(incompatible.unexpected_keys, [])
        self.assertIsNotNone(source_loss)
        self.assertTrue(torch.isfinite(source_loss).item())
        self.assertGreater(source_loss.item(), 0.0)
        torch.testing.assert_close(restored_output, source_output)
        torch.testing.assert_close(restored_loss, source_loss)

    def test_invalid_direct_mixture_nested_configuration_is_rejected(self):
        invalid = _mixture_mixing_config()
        invalid.stack_config = None

        with self.assertRaisesRegex(
            ValueError,
            r"^stack_config is required for a MixerAttention MixtureOfExpertsModelConfig\.",
        ):
            _mixer_config(mixing_model_config=invalid).build()

        invalid.stack_config = HierarchicalReasoningModelRecurrentConfig()
        with self.assertRaisesRegex(
            ValueError,
            r"^high_block_config and low_block_config .*HierarchicalReasoningModelRecurrentConfig\.",
        ):
            _mixer_config(mixing_model_config=invalid).build()

        invalid_recurrent = _recurrent_stack(3)
        invalid_recurrent.block_config = None
        with self.assertRaisesRegex(ValueError, "block_config is required"):
            _mixer_config(mixing_model_config=invalid_recurrent).build()

    def test_validator_owns_required_nested_mixing_configuration_checks(self):
        invalid_mixture = _mixture_mixing_config()
        invalid_mixture.stack_config = None
        with self.assertRaisesRegex(ValueError, "stack_config is required"):
            MixerAttentionValidator._validate_mixing_model_config(invalid_mixture)

        invalid_recurrent = _recurrent_stack(3)
        invalid_recurrent.block_config = None
        with self.assertRaisesRegex(ValueError, "block_config is required"):
            MixerAttentionValidator._validate_mixing_model_config(invalid_recurrent)

        nested_invalid_recurrent = _recurrent_stack(3)
        nested_invalid_recurrent.block_config = None
        outer_recurrent = _recurrent_stack(3)
        outer_recurrent.block_config = nested_invalid_recurrent
        with self.assertRaisesRegex(ValueError, "block_config is required"):
            MixerAttentionValidator._validate_mixing_model_config(outer_recurrent)

        invalid_hierarchical_reasoning_model = (
            HierarchicalReasoningModelRecurrentConfig(
                recurrent_layer_norm_position=LayerNormPositionOptions.DISABLED,
                recurrent_normalization=NormalizationOptions.LAYER_NORM,
                input_dim=3,
                output_dim=3,
                high_block_config=None,
                low_block_config=_linear_stack(3, 3),
                high_cycles=1,
                initial_iterations=1,
                iteration_increment=1,
                forward_calls_before_iteration_increment=1,
                low_cycles=1,
                initialization_standard_deviation=0.0,
            )
        )
        with self.assertRaisesRegex(ValueError, "high_block_config is required"):
            MixerAttentionValidator._validate_mixing_model_config(
                invalid_hierarchical_reasoning_model
            )

    def test_rejects_invalid_configuration(self):
        cases = (
            (
                MixerAttentionConfig(
                    embedding_dim=0,
                    sequence_length=3,
                    batch_first_flag=True,
                    mixing_model_config=_linear_stack(3, 3),
                ),
                ValueError,
                "embedding_dim must be greater than 0",
            ),
            (
                MixerAttentionConfig(
                    embedding_dim=2,
                    sequence_length=0,
                    batch_first_flag=True,
                    mixing_model_config=_linear_stack(3, 3),
                ),
                ValueError,
                "sequence_length must be greater than 0",
            ),
            (
                MixerAttentionConfig(
                    embedding_dim=2,
                    sequence_length=3,
                    batch_first_flag=None,
                    mixing_model_config=_linear_stack(3, 3),
                ),
                ValueError,
                "batch_first_flag is required",
            ),
            (
                MixerAttentionConfig(
                    embedding_dim=2,
                    sequence_length=3,
                    batch_first_flag=True,
                    mixing_model_config=LinearLayerConfig(
                        input_dim=3,
                        output_dim=3,
                        bias_flag=True,
                    ),
                ),
                TypeError,
                "mixing_model_config must be a LayerStackConfig or "
                "RecurrentCompositionConfig, or a MixtureOfExpertsModelConfig for "
                "MixerAttention, got LinearLayerConfig",
            ),
        )

        for config, error_type, message in cases:
            with self.subTest(message=message):
                with self.assertRaisesRegex(error_type, message):
                    config.build()

    def test_rejects_wrong_runtime_shape_type_and_empty_dimensions(self):
        model = _mixer_config(embedding_dim=2).build()
        cases = (
            (
                torch.randn(2, 4, 2),
                RuntimeError,
                "sequence length must be at most 3, got 4",
            ),
            (
                torch.randn(2, 3, 4),
                RuntimeError,
                "embedding width must be exactly 2, got 4",
            ),
            (torch.randn(3, 2), RuntimeError, "input must be rank three, got rank 2"),
            (
                torch.ones(2, 3, 2, dtype=torch.int64),
                RuntimeError,
                "input must be floating point",
            ),
            (
                torch.empty(0, 3, 2),
                RuntimeError,
                "batch, sequence, and embedding dimensions must be non-empty",
            ),
            (object(), TypeError, "input must be a Tensor, got object"),
        )

        for values, error_type, message in cases:
            with self.subTest(message=message):
                with self.assertRaisesRegex(error_type, f"^MixerAttention {message}"):
                    model(values, values, values)

    def test_rejects_non_self_masks_and_static_inputs(self):
        model = _mixer_config(embedding_dim=2).build()
        values = torch.randn(2, 3, 2)
        clone = values.clone()
        with self.assertRaisesRegex(
            RuntimeError,
            "^MixerAttention requires q, k, and v to be the same tensor object",
        ):
            model(values, clone, values)

        unsupported_cases = (
            ("attention_mask", torch.zeros(3, 3), "attention masks"),
            ("static_k", torch.zeros(2, 3, 2), "static key/value"),
            ("static_v", torch.zeros(2, 3, 2), "static key/value"),
        )
        for argument, unsupported_value, message in unsupported_cases:
            with self.subTest(argument=argument):
                with self.assertRaisesRegex(
                    RuntimeError, f"^MixerAttention does not support {message}"
                ):
                    model(values, values, values, **{argument: unsupported_value})

    def test_rejects_invalid_padding_masks(self):
        model = _mixer_config(embedding_dim=2).build()
        values = torch.randn(2, 3, 2)
        cases = (
            (
                torch.zeros(2, 2, dtype=torch.bool),
                "match batch and sequence dimensions",
            ),
            (
                torch.zeros(2, 3, device="meta", dtype=torch.bool),
                "match the input device",
            ),
            (torch.zeros(2, 3, dtype=torch.int64), "be Boolean or additive 0/-inf"),
            (torch.full((2, 3), 0.5), "be Boolean or additive 0/-inf"),
        )
        for padding_mask, message in cases:
            with self.subTest(message=message):
                with self.assertRaisesRegex(
                    ValueError, f"^MixerAttention key padding mask must {message}"
                ):
                    model(values, values, values, k_padding_mask=padding_mask)

    def test_rejects_non_shape_preserving_nested_output(self):
        model = _mixer_config(embedding_dim=2).build()
        model.processor.mixing_model = _WrongShapeModel()
        values = torch.randn(2, 3, 2)

        with self.assertRaisesRegex(
            RuntimeError, "^MixerAttention mixing model must preserve input shape"
        ):
            model(values, values, values)

    def test_rejects_invalid_nested_state_hidden_dtype_and_device(self):
        values = torch.randn(2, 3, 2)
        cases = (
            ("state", "must return a LayerState, got Tensor"),
            ("hidden", "LayerState.hidden must be a Tensor"),
            ("dtype", "must preserve dtype"),
            ("device", "must preserve device"),
        )

        for failure, message in cases:
            with self.subTest(failure=failure):
                model = _mixer_config(embedding_dim=2).build()
                model.processor.mixing_model = _InvalidNestedResultModel(failure)
                with self.assertRaisesRegex(
                    RuntimeError, f"^MixerAttention mixing model {message}"
                ):
                    model(values, values, values)

    def test_attention_monitor_handles_no_projectors_or_weights(self):
        model = _mixer_config(embedding_dim=2).build()
        host = _MonitorHost(model)
        monitor = AttentionMonitorCallback(log_every_n_steps=1)
        values = torch.randn(2, 3, 2)

        monitor.on_fit_start(object(), host)
        model(values, values, values)

        self.assertEqual(monitor._tracker_manager.module_names, ("attention",))
        self.assertEqual(monitor._tracker_manager.subscription_count, 0)
        self.assertIn("attention/attention/output_norm", host.logged)
        self.assertNotIn("attention/attention/q_norm_mean", host.logged)
        self.assertNotIn("attention/attention/entropy_mean", host.logged)
        monitor.on_fit_end(object(), host)

    def test_attention_monitor_discovers_every_supported_family_member_once(self):
        attention_config_kwargs = {
            "batch_size": 1,
            "num_heads": 1,
            "embedding_dim": 2,
            "target_sequence_length": 2,
            "source_sequence_length": 2,
            "experts_top_k": 1,
            "experts_num_experts": 2,
            "experts_stack_num_layers": 1,
        }
        host = torch.nn.Module()
        host.self_attention = build_attention_config(
            config_class=SelfAttentionConfig,
            **attention_config_kwargs,
        ).build()
        host.independent_attention = build_attention_config(
            config_class=IndependentAttentionConfig,
            **attention_config_kwargs,
        ).build()
        host.mixture_attention = build_attention_config(
            config_class=SparseTopKAttentionConfig,
            **attention_config_kwargs,
        ).build()
        host.mixer_attention = _mixer_config(
            embedding_dim=2,
            sequence_length=2,
        ).build()
        host.unrelated = torch.nn.Linear(2, 2)
        monitor = AttentionMonitorCallback(log_every_n_steps=1)

        for multi_head_attention in (
            host.self_attention,
            host.independent_attention,
            host.mixture_attention,
        ):
            self.assertIsInstance(
                multi_head_attention,
                MultiHeadAttentionAbstract,
            )
        self.assertNotIsInstance(
            host.mixer_attention,
            MultiHeadAttentionAbstract,
        )

        monitor.on_fit_start(object(), host)

        self.assertEqual(
            monitor._tracker_manager.module_names,
            (
                "self_attention",
                "independent_attention",
                "mixture_attention",
                "mixer_attention",
            ),
        )
        monitor.on_fit_end(object(), host)


class TestTransformerMixerAttention(unittest.TestCase):
    def test_encoder_and_decoder_self_processing_reject_cross_attention_config(self):
        independent_config = _cross_attention_config(
            embedding_dim=4,
            batch_size=2,
            target_sequence_length=3,
            source_sequence_length=3,
        )
        encoder_config = TransformerEncoderLayerConfig(
            embedding_dim=4,
            layer_norm_position=LayerNormPositionOptions.DISABLED,
            dropout_probability=0.0,
            residual_config=None,
            attention_config=independent_config,
            feed_forward_config=_feed_forward_config(4),
        )
        decoder_config = TransformerDecoderLayerConfig(
            embedding_dim=4,
            layer_norm_position=LayerNormPositionOptions.DISABLED,
            dropout_probability=0.0,
            residual_config=None,
            self_attention_config=independent_config,
            cross_attention_config=None,
            feed_forward_config=_feed_forward_config(4),
        )

        with self.assertRaisesRegex(TypeError, "attention_config must be"):
            TransformerEncoderLayer(encoder_config)
        with self.assertRaisesRegex(TypeError, "self_attention_config must be"):
            TransformerDecoderLayer(decoder_config)

    def test_encoder_uses_mixer_and_existing_feed_forward_branch(self):
        recurrent_config = RecurrentLayerConfig(
            recurrent_normalization=NormalizationOptions.LAYER_NORM,
            input_dim=3,
            output_dim=3,
            max_steps=2,
            initial_iterations=2,
            iteration_increment=1,
            forward_calls_before_iteration_increment=1,
            recurrent_layer_norm_position=LayerNormPositionOptions.DISABLED,
            block_config=_LossBlockConfig(input_dim=3, output_dim=3),
            gate_config=None,
            residual_config=None,
            halting_config=None,
            memory_config=None,
        )
        config = TransformerEncoderLayerConfig(
            embedding_dim=4,
            layer_norm_position=LayerNormPositionOptions.DISABLED,
            dropout_probability=0.0,
            residual_config=None,
            attention_config=_mixer_config(
                embedding_dim=4,
                mixing_model_config=recurrent_config,
            ),
            feed_forward_config=_feed_forward_config(4),
        )
        model = TransformerEncoderLayer(config)
        values = torch.randn(2, 3, 4, requires_grad=True)

        output, loss = model(values)
        (output.square().mean() + loss).backward()

        self.assertIsInstance(model.self_attention_model, MixerAttention)
        self.assertIsInstance(model.feed_forward_model, FeedForward)
        self.assertEqual(
            type(model.self_attention_layer).__name__,
            "_EncoderSelfAttentionLayer",
        )
        self.assertEqual(output.shape, values.shape)
        torch.testing.assert_close(loss, torch.tensor(0.5))
        self.assertIsNotNone(values.grad)

    def test_non_causal_decoder_self_mixing_without_cross_attention(self):
        config = TransformerDecoderLayerConfig(
            embedding_dim=4,
            layer_norm_position=LayerNormPositionOptions.DISABLED,
            dropout_probability=0.0,
            residual_config=None,
            self_attention_config=_mixer_config(embedding_dim=4),
            cross_attention_config=None,
            feed_forward_config=_feed_forward_config(4),
        )
        model = TransformerDecoderLayer(config)
        target = torch.randn(2, 3, 4)

        output, loss = model(target)

        self.assertIsInstance(model.self_attention_model, MixerAttention)
        self.assertIsNone(model.cross_attention_model)
        self.assertEqual(
            type(model.self_attention_layer).__name__,
            "_DecoderSelfAttentionLayer",
        )
        self.assertEqual(output.shape, target.shape)
        self.assertEqual(loss.shape, ())

    def test_decoder_self_mixing_coexists_with_ordinary_cross_attention(self):
        config = TransformerDecoderLayerConfig(
            embedding_dim=4,
            layer_norm_position=LayerNormPositionOptions.DISABLED,
            dropout_probability=0.0,
            residual_config=None,
            self_attention_config=_mixer_config(embedding_dim=4),
            cross_attention_config=_cross_attention_config(
                embedding_dim=4,
                batch_size=2,
                target_sequence_length=3,
                source_sequence_length=5,
            ),
            feed_forward_config=_feed_forward_config(4),
        )
        model = TransformerDecoderLayer(config)
        target = torch.randn(2, 3, 4, requires_grad=True)
        encoder_output = torch.randn(2, 5, 4, requires_grad=True)

        output, loss = model(target, encoder_output=encoder_output)
        (output.square().mean() + loss).backward()

        self.assertIsInstance(model.self_attention_model, MixerAttention)
        self.assertIsNotNone(model.cross_attention_model)
        self.assertEqual(output.shape, target.shape)
        self.assertIsNotNone(target.grad)
        self.assertIsNotNone(encoder_output.grad)

    def test_mixer_is_rejected_as_decoder_cross_attention(self):
        config = TransformerDecoderLayerConfig(
            embedding_dim=4,
            layer_norm_position=LayerNormPositionOptions.DISABLED,
            dropout_probability=0.0,
            residual_config=None,
            self_attention_config=_mixer_config(embedding_dim=4),
            cross_attention_config=_mixer_config(embedding_dim=4),
            feed_forward_config=_feed_forward_config(4),
        )

        with self.assertRaisesRegex(
            TypeError,
            "MixerAttentionConfig is self-processing only",
        ):
            TransformerDecoderLayer(config)


if __name__ == "__main__":
    unittest.main()


def test_mixer_masks_padding_and_preserves_valid_gradients():
    config = _mixer_config(sequence_length=7)
    model = config.build()
    inputs = torch.randn(2, 5, 4, requires_grad=True)
    padding = torch.tensor([[False, False, False, True, True], [False] * 5])
    output, _, _ = model(inputs, inputs, inputs, padding)
    perturbed = inputs.detach().clone().masked_fill(padding.unsqueeze(-1), 9999)
    perturbed_output, _, _ = model(perturbed, perturbed, perturbed, padding)
    torch.testing.assert_close(output, perturbed_output)
    padded_inputs = torch.nn.functional.pad(inputs, (0, 0, 0, 2))
    padded_mask = torch.nn.functional.pad(padding, (0, 2), value=True)
    padded_output, _, _ = model(
        padded_inputs, padded_inputs, padded_inputs, padded_mask
    )
    torch.testing.assert_close(padded_output[:, :5], output)
    assert torch.count_nonzero(padded_output[:, 5:]) == 0
    assert output.shape == inputs.shape
    assert torch.count_nonzero(output[padding]) == 0
    output.square().sum().backward()
    assert torch.count_nonzero(inputs.grad[padding]) == 0
    assert inputs.grad[~padding].abs().sum() > 0
    restored = config.build()
    restored.load_state_dict(model.state_dict(), strict=True)
    torch.testing.assert_close(restored(inputs, inputs, inputs, padding)[0], output)
