import unittest
from types import SimpleNamespace
from typing import Never

import torch

from emperor.transformer import (
    Transformer,
    TransformerConfig,
    TransformerDecoderLayer,
    TransformerEncoderLayer,
)
from emperor.transformer._validation import TransformerValidator
from unit.test_transformer import decoder_stack, encoder_stack


class TestTransformerValidatorAdapter(unittest.TestCase):
    def test_construction_resolves_the_layout_through_the_selected_validator(
        self,
    ) -> None:
        class RejectingLayout(TransformerValidator):
            @staticmethod
            def _resolve_layout(
                encoder: tuple[object, ...], decoder: tuple[object, ...]
            ) -> Never:
                raise RuntimeError(
                    f"layout received {len(encoder)} encoder and {len(decoder)} decoder layers"
                )

        class RestrictedTransformer(Transformer):
            VALIDATOR = RejectingLayout

        config = TransformerConfig(
            encoder_stack_config=encoder_stack(num_layers=1),
            decoder_stack_config=decoder_stack(num_layers=1),
        )
        before = torch.random.get_rng_state()
        with self.assertRaisesRegex(
            RuntimeError, "layout received 1 encoder and 1 decoder layers"
        ):
            RestrictedTransformer(config)
        self.assertTrue(torch.equal(before, torch.random.get_rng_state()))

    def test_transformer_modules_share_the_validator_adapter(self):
        module_types = (
            Transformer,
            TransformerEncoderLayer,
            TransformerDecoderLayer,
        )

        for module_type in module_types:
            with self.subTest(module_type=module_type.__name__):
                self.assertIs(module_type.VALIDATOR, TransformerValidator)

    def test_build_orchestration_dispatches_through_subclass(self):
        class TrackingValidator(TransformerValidator):
            @staticmethod
            def _validate_decoder_cross_attention_has_encoder(
                encoder_stack_config,
                decoder_stack_config,
            ):
                raise RuntimeError("substituted structural validator was called")

        model = SimpleNamespace(
            cfg=SimpleNamespace(
                encoder_stack_config=encoder_stack(),
                decoder_stack_config=None,
            )
        )

        with self.assertRaisesRegex(
            RuntimeError,
            "substituted structural validator was called",
        ):
            TrackingValidator.validate_transformer(model)

    def test_decoder_uses_the_same_layout_check_at_construction_and_forward(self):
        layouts = []

        class TrackingValidator(TransformerValidator):
            @staticmethod
            def _validate_decoder_layouts(target, cross):
                layouts.append((target, cross))

        class TrackingDecoder(TransformerDecoderLayer):
            VALIDATOR = TrackingValidator

        config = decoder_stack(embedding_dim=4).layer_config.layer_model_config
        decoder = TrackingDecoder(config)
        self.assertEqual(layouts, [(True, True)])

        decoder(torch.zeros(2, 3, 4), encoder_output=torch.zeros(2, 5, 4))
        self.assertEqual(layouts, [(True, True), (True, True)])

    def test_construction_dispatches_through_module_adapter(self):
        class TrackingValidator(TransformerValidator):
            @classmethod
            def validate_transformer(cls, model):
                raise RuntimeError("substituted construction validator was called")

        class TrackingTransformer(Transformer):
            VALIDATOR = TrackingValidator

        with self.assertRaisesRegex(
            RuntimeError,
            "substituted construction validator was called",
        ):
            TrackingTransformer(TransformerConfig())

    def test_runtime_dispatches_through_module_adapter(self):
        class RejectingValidator(TransformerValidator):
            @staticmethod
            def validate_transformer_forward_inputs(
                model,
                source_token_embeddings,
                target_token_embeddings,
            ):
                raise RuntimeError("substituted runtime validator was called")

        class RejectingTransformer(Transformer):
            VALIDATOR = RejectingValidator

        model = RejectingTransformer.__new__(RejectingTransformer)
        torch.nn.Module.__init__(model)

        with self.assertRaisesRegex(
            RuntimeError,
            "substituted runtime validator was called",
        ):
            model()


if __name__ == "__main__":
    unittest.main()
