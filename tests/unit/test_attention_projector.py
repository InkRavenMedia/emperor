import unittest

import torch

from emperor.attention import (
    IndependentAttentionConfig,
    SelfAttentionConfig,
    SelfAttentionProjectionStrategy,
    SparseTopKAttentionConfig,
)
from emperor.attention._ops.projection import ProjectorBase
from emperor.attention._runtime import (
    AttentionProjectionState,
    MultiHeadAttentionInputs,
)
from emperor.attention._variants.independent.projection import IndependentProjector
from emperor.attention._variants.mixture.projection import (
    SparseTopKAttentionProjector,
)
from emperor.attention._variants.self_attention.projection import (
    SelfAttentionProjector,
)
from emperor.experts._base import MixtureOfExperts
from emperor.layers import Layer, LayerStack, LayerState, RecurrentLayer
from support.attention import build_attention_config

PROJECTION_KINDS = ["base", "adaptive"]


def attention_inputs(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
) -> MultiHeadAttentionInputs:
    return MultiHeadAttentionInputs(
        query=query,
        key=key,
        value=value,
    )


class LossReturningModel(torch.nn.Module):
    def forward(self, state):
        return LayerState(hidden=state.hidden * 2, loss=state.hidden.mean())


class TestProjectorBase(unittest.TestCase):
    def model(self):
        cfg = build_attention_config(
            config_class=IndependentAttentionConfig,
            batch_size=1,
            num_heads=1,
            embedding_dim=2,
            target_sequence_length=1,
            source_sequence_length=1,
        )
        return ProjectorBase(cfg)

    def test_forward_accumulates_returned_auxiliary_loss(self):
        model = self.model()
        values = torch.tensor([[1.0, 3.0]])

        state = AttentionProjectionState()
        output = model._forward_accumulating_loss(LossReturningModel(), values, state)

        torch.testing.assert_close(output, values * 2)
        torch.testing.assert_close(state.auxiliary_loss, values.mean())

    def test_compute_qkv_projections_is_abstract(self):
        model = self.model()
        values = torch.randn(1, 1, 2)

        with self.assertRaises(NotImplementedError) as caught:
            model.compute_qkv_projections(attention_inputs(values, values, values))
        self.assertEqual(
            str(caught.exception),
            "compute_qkv_projections must be implemented by subclass.",
        )


class TestSelfAttentionProjector(unittest.TestCase):
    def test_validated_strategy_guard_rejects_post_construction_mutation(self):
        cfg = build_attention_config(
            config_class=SelfAttentionConfig,
            embedding_dim=2,
            num_heads=1,
            query_key_projection_dim=2,
            value_projection_dim=2,
        )
        projector = SelfAttentionProjector(cfg)
        projector.projection_strategy = object()
        values = torch.randn(1, 1, 2)

        with self.assertRaisesRegex(
            AssertionError,
            "projection_strategy was validated during construction",
        ):
            projector.compute_qkv_projections(attention_inputs(values, values, values))

    def test_invalid_projection_strategy_is_rejected(self):
        cfg = build_attention_config(
            config_class=SelfAttentionConfig,
            embedding_dim=2,
            num_heads=1,
            query_key_projection_dim=2,
            value_projection_dim=2,
        )
        cfg.projection_strategy = object()

        with self.assertRaises(ValueError) as caught:
            SelfAttentionProjector(cfg)
        self.assertEqual(
            str(caught.exception),
            "projection_strategy must be FUSED, FUSED_KEY_VALUE, or SEPARATE for "
            "SelfAttentionProjector, got <object object at "
            f"{hex(id(cfg.projection_strategy))}>.",
        )

    def test_fused_projection_split_preserves_exact_qkv_slices(self):
        cfg = build_attention_config(
            config_class=SelfAttentionConfig,
            batch_size=1,
            num_heads=1,
            embedding_dim=4,
            query_key_projection_dim=4,
            value_projection_dim=4,
        )
        model = SelfAttentionProjector(cfg)
        fused = torch.arange(24.0).view(2, 1, 12)

        query, key, value = (
            model._SelfAttentionProjector__split_self_attention_projection(fused)
        )

        torch.testing.assert_close(query, fused[..., :4])
        torch.testing.assert_close(key, fused[..., 4:8])
        torch.testing.assert_close(value, fused[..., 8:])

    def test_init(self):
        for projection_kind in PROJECTION_KINDS:
            with self.subTest(projection_kind=projection_kind):
                embedding_dim = 12
                c = build_attention_config(
                    config_class=SelfAttentionConfig,
                    projection_kind=projection_kind,
                    embedding_dim=embedding_dim,
                    query_key_projection_dim=embedding_dim,
                    value_projection_dim=embedding_dim,
                )
                m = SelfAttentionProjector(c)
                self.assertEqual(m.embedding_dim, embedding_dim)
                self.assertIsInstance(m.qkv_model, (Layer, LayerStack))
                self.assertIsNone(m.query_model)
                self.assertIsNone(m.key_value_model)
                self.assertIsNone(m.key_model)
                self.assertIsNone(m.value_model)

    def test_fused_key_value_strategy_builds_query_and_key_value_models(self):
        cfg = build_attention_config(
            config_class=SelfAttentionConfig,
            embedding_dim=12,
            query_key_projection_dim=12,
            value_projection_dim=12,
            self_attention_projection_strategy=(
                SelfAttentionProjectionStrategy.FUSED_KEY_VALUE
            ),
        )

        model = SelfAttentionProjector(cfg)

        self.assertIsNone(model.qkv_model)
        self.assertIsInstance(model.query_model, (Layer, LayerStack))
        self.assertIsInstance(model.key_value_model, (Layer, LayerStack))
        self.assertIsNone(model.key_model)
        self.assertIsNone(model.value_model)

    def test_fused_key_value_strategy_matches_separate_projections(self):
        embedding_dim = 4
        shared_config_kwargs = dict(
            config_class=SelfAttentionConfig,
            batch_size=2,
            embedding_dim=embedding_dim,
            query_key_projection_dim=embedding_dim,
            value_projection_dim=embedding_dim,
            target_sequence_length=3,
            source_sequence_length=5,
        )
        fused_key_value_config = build_attention_config(
            **shared_config_kwargs,
            self_attention_projection_strategy=(
                SelfAttentionProjectionStrategy.FUSED_KEY_VALUE
            ),
        )
        separate_config = build_attention_config(
            **shared_config_kwargs,
            self_attention_projection_strategy=(
                SelfAttentionProjectionStrategy.SEPARATE
            ),
        )
        fused_key_value = SelfAttentionProjector(fused_key_value_config)
        separate = SelfAttentionProjector(separate_config)

        with torch.no_grad():
            fused_query_layer = fused_key_value.query_model.layers[0].model
            separate_query_layer = separate.query_model.layers[0].model
            separate_query_layer.weight_params.copy_(fused_query_layer.weight_params)
            separate_query_layer.bias_params.copy_(fused_query_layer.bias_params)

            fused_key_value_layer = fused_key_value.key_value_model.layers[0].model
            fused_key_weight, fused_value_weight = (
                fused_key_value_layer.weight_params.chunk(2, dim=1)
            )
            fused_key_bias, fused_value_bias = fused_key_value_layer.bias_params.chunk(
                2
            )
            separate_key_layer = separate.key_model.layers[0].model
            separate_value_layer = separate.value_model.layers[0].model
            separate_key_layer.weight_params.copy_(fused_key_weight)
            separate_key_layer.bias_params.copy_(fused_key_bias)
            separate_value_layer.weight_params.copy_(fused_value_weight)
            separate_value_layer.bias_params.copy_(fused_value_bias)

        query = torch.randn(3, 2, embedding_dim)
        context = torch.randn(5, 2, embedding_dim)

        fused_key_value_projections = fused_key_value.compute_qkv_projections(
            attention_inputs(query, context, context)
        )
        separate_projections = separate.compute_qkv_projections(
            attention_inputs(query, context, context)
        )

        for projection_name in ("query", "key", "value"):
            with self.subTest(projection=projection_name):
                torch.testing.assert_close(
                    getattr(fused_key_value_projections, projection_name),
                    getattr(separate_projections, projection_name),
                )

    def test_fused_key_value_state_dict_strictly_round_trips(self):
        cfg = build_attention_config(
            config_class=SelfAttentionConfig,
            embedding_dim=4,
            query_key_projection_dim=4,
            value_projection_dim=4,
            self_attention_projection_strategy=(
                SelfAttentionProjectionStrategy.FUSED_KEY_VALUE
            ),
        )
        model = SelfAttentionProjector(cfg)
        expected_projection_shapes = {
            "query_model.layers.0.model.weight_params": (4, 4),
            "query_model.layers.0.model.bias_params": (4,),
            "key_value_model.layers.0.model.weight_params": (4, 8),
            "key_value_model.layers.0.model.bias_params": (8,),
        }

        state_dict = model.state_dict()
        for parameter_name, expected_shape in expected_projection_shapes.items():
            with self.subTest(parameter=parameter_name):
                self.assertEqual(
                    tuple(state_dict[parameter_name].shape),
                    expected_shape,
                )

        restored = SelfAttentionProjector(cfg)
        restored.load_state_dict(state_dict, strict=True)

    def test_separate_strategy_builds_named_projection_models(self):
        cfg = build_attention_config(
            config_class=SelfAttentionConfig,
            embedding_dim=12,
            query_key_projection_dim=12,
            value_projection_dim=12,
            self_attention_projection_strategy=(
                SelfAttentionProjectionStrategy.SEPARATE
            ),
        )

        model = SelfAttentionProjector(cfg)

        self.assertIsNone(model.qkv_model)
        self.assertIsInstance(model.query_model, (Layer, LayerStack))
        self.assertIsNone(model.key_value_model)
        self.assertIsInstance(model.key_model, (Layer, LayerStack))
        self.assertIsInstance(model.value_model, (Layer, LayerStack))

    def test_separate_recurrent_strategy_forwards_and_backpropagates(self):
        torch.manual_seed(0)
        cfg = build_attention_config(
            config_class=SelfAttentionConfig,
            batch_size=2,
            num_heads=2,
            embedding_dim=8,
            query_key_projection_dim=8,
            value_projection_dim=8,
            target_sequence_length=4,
            source_sequence_length=4,
            projection_kind="recurrent",
            self_attention_projection_strategy=(
                SelfAttentionProjectionStrategy.SEPARATE
            ),
        )
        attention = cfg.build()
        inputs = torch.randn(4, 2, 8, requires_grad=True)

        output, attention_weights, auxiliary_loss = attention(
            inputs,
            inputs,
            inputs,
        )

        self.assertEqual(output.shape, inputs.shape)
        self.assertIsNone(attention_weights)
        self.assertIsNone(auxiliary_loss)
        self.assertIsInstance(attention.projector.output_model, RecurrentLayer)
        self.assertIsInstance(attention.projector.query_model, RecurrentLayer)
        self.assertIsInstance(attention.projector.key_model, RecurrentLayer)
        self.assertIsInstance(attention.projector.value_model, RecurrentLayer)

        output.square().mean().backward()
        self.assertIsNotNone(inputs.grad)
        self.assertTrue(torch.any(inputs.grad.abs() > 0))
        projection_models = {
            "query": attention.projector.query_model,
            "key": attention.projector.key_model,
            "value": attention.projector.value_model,
            "output": attention.projector.output_model,
        }
        for label, projection_model in projection_models.items():
            with self.subTest(projection_model=label):
                gradients = [
                    parameter.grad
                    for parameter in projection_model.parameters()
                    if parameter.requires_grad
                ]
                self.assertTrue(
                    any(
                        gradient is not None and torch.any(gradient.abs() > 0)
                        for gradient in gradients
                    ),
                    f"Expected non-zero gradients through the {label} projection.",
                )

    def test__split_self_attention_projection(self):
        embedding_dim = 12
        c = build_attention_config(
            config_class=SelfAttentionConfig,
            embedding_dim=embedding_dim,
            query_key_projection_dim=embedding_dim,
            value_projection_dim=embedding_dim,
        )
        m = SelfAttentionProjector(c)
        shared_projection_embeding_dim = embedding_dim * 3
        shared_projections = torch.randn(
            c.target_sequence_length,
            c.batch_size,
            shared_projection_embeding_dim,
        )

        query_projections, key_projections, value_projections = (
            m._SelfAttentionProjector__split_self_attention_projection(
                shared_projections
            )
        )
        expected_shape = (c.target_sequence_length, c.batch_size, embedding_dim)
        self.assertEqual(query_projections.shape, expected_shape)
        self.assertEqual(key_projections.shape, expected_shape)
        self.assertEqual(value_projections.shape, expected_shape)

    def test__compute_projection(self):
        for projection_kind in PROJECTION_KINDS:
            with self.subTest(projection_kind=projection_kind):
                embedding_dim = 18
                c = build_attention_config(
                    config_class=SelfAttentionConfig,
                    projection_kind=projection_kind,
                    embedding_dim=embedding_dim,
                    query_key_projection_dim=embedding_dim,
                    value_projection_dim=embedding_dim,
                )
                m = SelfAttentionProjector(c)

                tensor = torch.randn(
                    c.target_sequence_length, c.batch_size, c.embedding_dim
                )

                projected_tensor = m._compute_projection(
                    tensor, m.qkv_model, AttentionProjectionState()
                )

                expected_shape = (
                    c.target_sequence_length,
                    c.batch_size,
                    c.embedding_dim * 3,
                )
                self.assertIsInstance(projected_tensor, torch.Tensor)
                self.assertEqual(projected_tensor.shape, expected_shape)

    def test_compute_qkv_projections(self):
        for projection_kind in PROJECTION_KINDS:
            with self.subTest(projection_kind=projection_kind):
                embedding_dim = 12
                c = build_attention_config(
                    config_class=SelfAttentionConfig,
                    projection_kind=projection_kind,
                    embedding_dim=embedding_dim,
                    query_key_projection_dim=embedding_dim,
                    value_projection_dim=embedding_dim,
                )
                m = SelfAttentionProjector(c)

                tensor = torch.randn(
                    c.target_sequence_length, c.batch_size, c.embedding_dim
                )

                projections = m.compute_qkv_projections(
                    attention_inputs(tensor, tensor, tensor)
                )

                expected_shape = (
                    c.target_sequence_length,
                    c.batch_size,
                    c.embedding_dim,
                )
                self.assertIsInstance(projections, MultiHeadAttentionInputs)
                self.assertEqual(projections.query.shape, expected_shape)
                self.assertEqual(projections.key.shape, expected_shape)
                self.assertEqual(projections.value.shape, expected_shape)

    def test_compute_output_projection(self):
        for projection_kind in PROJECTION_KINDS:
            with self.subTest(projection_kind=projection_kind):
                embedding_dim = 18
                c = build_attention_config(
                    config_class=SelfAttentionConfig,
                    projection_kind=projection_kind,
                    embedding_dim=embedding_dim,
                    query_key_projection_dim=embedding_dim,
                    value_projection_dim=embedding_dim,
                )
                m = SelfAttentionProjector(c)

                tensor = torch.randn(
                    c.target_sequence_length, c.batch_size, c.embedding_dim
                )

                attention_output = m.compute_output_projection(
                    tensor, AttentionProjectionState()
                )

                expected_shape = (
                    c.target_sequence_length,
                    c.batch_size,
                    c.embedding_dim,
                )
                self.assertIsInstance(attention_output, torch.Tensor)
                self.assertEqual(attention_output.shape, expected_shape)


class TestIndependentProjector(unittest.TestCase):
    def test_init(self):
        for projection_kind in PROJECTION_KINDS:
            with self.subTest(projection_kind=projection_kind):
                c = build_attention_config(
                    config_class=IndependentAttentionConfig,
                    projection_kind=projection_kind,
                    query_key_projection_dim=16,
                    value_projection_dim=20,
                )
                m = IndependentProjector(c)
                self.assertIsInstance(m.query_model, (Layer, LayerStack))
                self.assertIsInstance(m.key_model, (Layer, LayerStack))
                self.assertIsInstance(m.value_model, (Layer, LayerStack))

    def test__compute_projection(self):
        for projection_kind in PROJECTION_KINDS:
            with self.subTest(projection_kind=projection_kind):
                c = build_attention_config(
                    config_class=IndependentAttentionConfig,
                    projection_kind=projection_kind,
                    query_key_projection_dim=16,
                    value_projection_dim=20,
                )
                m = IndependentProjector(c)

                tensor = torch.randn(
                    c.target_sequence_length, c.batch_size, c.embedding_dim
                )

                projected_tensor = m._compute_projection(
                    tensor, m.query_model, AttentionProjectionState()
                )

                expected_shape = (
                    c.target_sequence_length,
                    c.batch_size,
                    m.query_key_projection_dim,
                )
                self.assertIsInstance(projected_tensor, torch.Tensor)
                self.assertEqual(projected_tensor.shape, expected_shape)

    def test_compute_qkv_projections(self):
        for projection_kind in PROJECTION_KINDS:
            with self.subTest(projection_kind=projection_kind):
                c = build_attention_config(
                    config_class=IndependentAttentionConfig,
                    projection_kind=projection_kind,
                    query_key_projection_dim=16,
                    value_projection_dim=20,
                )
                m = IndependentProjector(c)

                tensor = torch.randn(
                    c.target_sequence_length, c.batch_size, c.embedding_dim
                )

                projections = m.compute_qkv_projections(
                    attention_inputs(tensor, tensor, tensor)
                )

                expected_shape = (
                    c.target_sequence_length,
                    c.batch_size,
                    m.query_key_projection_dim,
                )
                expected_value_shape = (
                    c.target_sequence_length,
                    c.batch_size,
                    m.value_projection_dim,
                )
                self.assertIsInstance(projections, MultiHeadAttentionInputs)
                self.assertEqual(projections.query.shape, expected_shape)
                self.assertEqual(projections.key.shape, expected_shape)
                self.assertEqual(projections.value.shape, expected_value_shape)


class TestSparseTopKAttentionProjector(unittest.TestCase):
    def model(self, *, use_kv_expert_models_flag=False):
        cfg = build_attention_config(
            config_class=SparseTopKAttentionConfig,
            batch_size=2,
            num_heads=2,
            embedding_dim=8,
            query_key_projection_dim=8,
            value_projection_dim=6,
            experts_top_k=2,
            experts_num_experts=4,
            experts_compute_expert_mixture_flag=False,
            experts_stack_num_layers=1,
            use_kv_expert_models_flag=use_kv_expert_models_flag,
        )
        return SparseTopKAttentionProjector(cfg)

    def test_projector_owns_no_routing_or_loss_tensors(self):
        model = self.model()

        for field in ("probabilities", "indices", "skip_mask", "auxiliary_loss"):
            self.assertFalse(hasattr(model, field))

    def test_init(self):
        for use_kv_expert_models_flag in (True, False):
            with self.subTest(use_kv_expert_models_flag=use_kv_expert_models_flag):
                c = build_attention_config(
                    config_class=SparseTopKAttentionConfig,
                    query_key_projection_dim=12,
                    value_projection_dim=12,
                    embedding_dim=12,
                    use_kv_expert_models_flag=use_kv_expert_models_flag,
                )
                m = SparseTopKAttentionProjector(c)

                self.assertIsInstance(m.query_model, MixtureOfExperts)
                self.assertIsInstance(m.output_model, MixtureOfExperts)
                if use_kv_expert_models_flag:
                    self.assertIsInstance(m.key_model, MixtureOfExperts)
                    self.assertIsInstance(m.value_model, MixtureOfExperts)
                else:
                    self.assertIsInstance(m.key_model, (Layer, LayerStack))
                    self.assertIsInstance(m.value_model, (Layer, LayerStack))

    def test_shared_key_projection_preserves_the_token_layout(self):
        c = build_attention_config(
            config_class=SparseTopKAttentionConfig,
            query_key_projection_dim=12,
            value_projection_dim=12,
            embedding_dim=12,
            experts_compute_expert_mixture_flag=False,
            experts_stack_num_layers=1,
        )
        m = SparseTopKAttentionProjector(c)

        tensor = torch.randn(c.target_sequence_length, c.batch_size, c.embedding_dim)

        projected_tensor = m.compute_qkv_projections(
            attention_inputs(tensor, tensor, tensor)
        ).key

        expected_shape = (
            c.target_sequence_length,
            c.batch_size,
            m.query_key_projection_dim,
        )
        self.assertIsInstance(projected_tensor, torch.Tensor)
        self.assertEqual(projected_tensor.shape, expected_shape)

    def test_compute_qkv_projections(self):
        for use_kv_expert_models_flag in (True, False):
            with self.subTest(use_kv_expert_models_flag=use_kv_expert_models_flag):
                c = build_attention_config(
                    config_class=SparseTopKAttentionConfig,
                    query_key_projection_dim=14,
                    value_projection_dim=14,
                    embedding_dim=14,
                    target_sequence_length=7,
                    source_sequence_length=7,
                    use_kv_expert_models_flag=use_kv_expert_models_flag,
                    experts_compute_expert_mixture_flag=False,
                    experts_stack_num_layers=1,
                )
                m = SparseTopKAttentionProjector(c)

                tensor = torch.randn(
                    c.target_sequence_length, c.batch_size, c.embedding_dim
                )

                projections = m.compute_qkv_projections(
                    attention_inputs(tensor, tensor, tensor)
                )

                expected_top_k_shape = (
                    c.target_sequence_length,
                    c.batch_size,
                    m.top_k,
                    m.query_key_projection_dim,
                )
                expected_shape = (
                    c.target_sequence_length,
                    c.batch_size,
                    m.query_key_projection_dim,
                )

                self.assertIsInstance(projections, MultiHeadAttentionInputs)
                self.assertEqual(projections.query.shape, expected_top_k_shape)
                if use_kv_expert_models_flag:
                    self.assertEqual(projections.key.shape, expected_top_k_shape)
                    self.assertEqual(projections.value.shape, expected_top_k_shape)
                else:
                    self.assertEqual(projections.key.shape, expected_shape)
                    self.assertEqual(projections.value.shape, expected_shape)

    def test_compute_output_projection(self):
        c = build_attention_config(
            config_class=SparseTopKAttentionConfig,
            embedding_dim=12,
            query_key_projection_dim=12,
            value_projection_dim=12,
        )
        m = SparseTopKAttentionProjector(c)

        tensor = torch.randn(c.target_sequence_length, c.batch_size, c.embedding_dim)
        projections = m.compute_qkv_projections(
            attention_inputs(tensor, tensor, tensor)
        )
        routing = projections.projection_state.routing
        self.assertIsNotNone(routing.probabilities)
        self.assertIsNotNone(routing.indices)
        routing.skip_mask = torch.zeros_like(
            routing.probabilities[:, :1], dtype=torch.bool
        )

        weighted_values = torch.randn(
            c.target_sequence_length,
            c.batch_size,
            m.top_k,
            c.embedding_dim,
        )

        attention_output = m.compute_output_projection(
            weighted_values, projections.projection_state
        )

        expected_shape = (
            c.target_sequence_length * c.batch_size,
            c.embedding_dim,
        )
        self.assertIsInstance(attention_output, torch.Tensor)
        self.assertEqual(attention_output.shape, expected_shape)

    def test_projecting_the_same_input_twice_produces_independent_state(self):
        model = self.model()
        features = torch.randn(4, 2, 8)
        inputs = attention_inputs(features, features, features)
        first = model.compute_qkv_projections(inputs).projection_state
        first.routing.skip_mask = torch.ones(8, 1, dtype=torch.bool)
        first.add_loss(torch.tensor(3.0))
        second = model.compute_qkv_projections(inputs).projection_state

        self.assertIsNot(first, second)
        self.assertIsNot(first.routing, second.routing)
        self.assertIsNone(second.routing.skip_mask)
        self.assertIsNone(inputs.projection_state.routing)
        self.assertIsNone(inputs.projection_state.auxiliary_loss)
        torch.testing.assert_close(first.auxiliary_loss, second.auxiliary_loss + 3.0)


class TestProjectorDispatch(unittest.TestCase):
    def test_leaf_runtime_builds_expected_projector(self):
        expected_map = {
            SelfAttentionConfig: SelfAttentionProjector,
            IndependentAttentionConfig: IndependentProjector,
            SparseTopKAttentionConfig: (SparseTopKAttentionProjector),
        }
        for config_class, expected_cls in expected_map.items():
            for projection_kind in PROJECTION_KINDS:
                with self.subTest(
                    config_class=config_class,
                    projection_kind=projection_kind,
                ):
                    qkv_dim = 12 if config_class == SelfAttentionConfig else 12
                    c = build_attention_config(
                        config_class=config_class,
                        projection_kind=projection_kind,
                        embedding_dim=12,
                        query_key_projection_dim=qkv_dim,
                        value_projection_dim=qkv_dim,
                    )
                    m = c.build()
                    self.assertIsInstance(m.projector, expected_cls)


class TestProjectionBoundaries(unittest.TestCase):
    def test_masked_processor_requires_a_score_implementation(self):
        from emperor.attention._ops.processing import MaskedAttentionProcessor

        config = build_attention_config(IndependentAttentionConfig)
        layer = config.build()
        processor = MaskedAttentionProcessor(config, layer.projector, layer.reshaper)
        tokens = torch.randn(4, 2, 12)
        with self.assertRaises(NotImplementedError):
            processor._compute_masked_attention_weights(
                attention_inputs(tokens, tokens, tokens)
            )

    def test_independent_projector_requires_a_shared_template(self):
        config = build_attention_config(IndependentAttentionConfig)
        config.projection_model_config = None
        with self.assertRaisesRegex(ValueError, "projection_model_config"):
            IndependentProjector(config)

    def test_branch_count_requires_a_concrete_mixture_and_experts(self):
        from emperor.attention import SoftMixtureAttentionConfig
        from emperor.attention._variants.mixture.config import MixtureAttentionConfig

        with self.assertRaises(NotImplementedError):
            _ = MixtureAttentionConfig().expert_branch_count
        for config in (SparseTopKAttentionConfig(), SoftMixtureAttentionConfig()):
            with self.subTest(config=type(config).__name__):
                with self.assertRaisesRegex(ValueError, "requires experts_config"):
                    _ = config.expert_branch_count

    def test_sparse_projector_cannot_use_an_unindexed_sampler(self):
        from dataclasses import replace

        config = build_attention_config(SparseTopKAttentionConfig)
        sampler_config = config.experts_config.sampler_config
        full = replace(sampler_config, top_k=sampler_config.num_experts)
        projector = config.build().projector
        projector.sampler = full.build_with_router_input_dim(config.embedding_dim)
        tokens = torch.randn(4, 2, 12)
        with self.assertRaisesRegex(RuntimeError, "indexed expert routes"):
            projector.compute_qkv_projections(attention_inputs(tokens, tokens, tokens))

    def test_output_projection_requires_routing_from_its_own_query(self):
        from tests.unit.test_attention_soft_moe import attention_config

        sparse = build_attention_config(SparseTopKAttentionConfig)
        for config in (sparse, attention_config()):
            with self.subTest(config=type(config).__name__):
                projector = config.build().projector
                with self.assertRaisesRegex(RuntimeError, "output requires the query"):
                    projector.compute_output_projection(
                        torch.empty(0), AttentionProjectionState()
                    )

    def test_soft_projector_requires_layout_before_compressing_queries(self):
        from tests.unit.test_attention_soft_moe import attention_config

        projector = attention_config().build().projector
        tokens = torch.randn(5, 2, 8)
        with self.assertRaisesRegex(RuntimeError, "resolved runtime layout"):
            projector.compute_qkv_projections(attention_inputs(tokens, tokens, tokens))
