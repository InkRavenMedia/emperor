import dataclasses
import importlib
import unittest
from pathlib import Path

import emperor.layers as layers
import emperor.transformer as transformer
import emperor.transformer.sequence_expansion as sequence_expansion

TRANSFORMER_EXPORTS = (
    "SequenceExpansion",
    "SequenceExpansionConfig",
    "SequenceExpansionRecord",
    "SequenceExpansionResult",
    "TransformerEncoderLayerState",
    "Transformer",
    "TransformerConfig",
    "DisabledSelfAttentionConfig",
    "TransformerEncoderLayer",
    "TransformerEncoderBlockLayer",
    "TransformerDecoderBlockLayer",
    "TransformerDecoderLayerState",
    "TransformerDecoderLayer",
    "TransformerEncoderLayerConfig",
    "TransformerEncoderBlockLayerConfig",
    "TransformerDecoderBlockLayerConfig",
    "TransformerDecoderLayerConfig",
    "SoftMoEStackBuilder",
    "FeedForward",
    "FeedForwardConfig",
    "SwiGLUFeedForward",
    "SwiGLUFeedForwardConfig",
)

REMOVED_EXPORTS = (
    "TransformerEncoderStack",
    "TransformerDecoderStack",
    "TransformerEncoderStackConfig",
    "TransformerDecoderStackConfig",
    "ControllerStackOptions",
    "DynamicMemoryOptions",
    "LayerControllerOptions",
    "RecurrentControllerOptions",
    "SubmoduleStackOptions",
    "SubmoduleStackSource",
    "TransformerAttentionOptions",
    "TransformerFeedForwardOptions",
    "TransformerPathOptions",
    "TransformerStackOptions",
    "attention_options_from_config",
    "configure_transformer_submodule",
    "expand_transformer_path_locks",
    "feed_forward_options_from_config",
    "resolve_controller_stack_options",
    "resolve_transformer_path_options",
)


class TestTransformerInterface(unittest.TestCase):
    def test_exact_component_exports(self):
        self.assertEqual(transformer.__all__, TRANSFORMER_EXPORTS)
        for name in TRANSFORMER_EXPORTS:
            self.assertIsNotNone(getattr(transformer, name))

    def test_removed_construction_exports_are_unavailable(self):
        for name in REMOVED_EXPORTS:
            with self.subTest(name=name):
                with self.assertRaises(AttributeError):
                    getattr(transformer, name)

    def test_exports_resolve_to_their_implementation_modules(self):
        expected_modules = {
            "SequenceExpansionConfig": "emperor.transformer.sequence_expansion._config",
            "TransformerConfig": "emperor.transformer._config",
            "DisabledSelfAttentionConfig": "emperor.transformer._config",
            "TransformerEncoderLayerConfig": "emperor.transformer._config",
            "TransformerEncoderBlockLayerConfig": "emperor.transformer._config",
            "TransformerDecoderBlockLayerConfig": "emperor.transformer._config",
            "TransformerDecoderLayerConfig": "emperor.transformer._config",
            "TransformerEncoderLayer": "emperor.transformer._layers.encoder",
            "TransformerDecoderLayer": "emperor.transformer._layers.decoder",
            "TransformerEncoderBlockLayer": "emperor.transformer._layers.blocks",
            "TransformerDecoderBlockLayer": "emperor.transformer._layers.blocks",
            "FeedForward": "emperor.transformer._feed_forward.variants.standard",
            "FeedForwardConfig": "emperor.transformer._feed_forward.config",
            "SwiGLUFeedForward": "emperor.transformer._feed_forward.variants.swiglu",
            "SwiGLUFeedForwardConfig": "emperor.transformer._feed_forward.config",
            "SoftMoEStackBuilder": "emperor.transformer._feed_forward.soft_moe",
        }
        for name, module_name in expected_modules.items():
            with self.subTest(name=name):
                exported = getattr(transformer, name)
                self.assertEqual(exported.__module__, module_name)
                self.assertIs(
                    exported, getattr(importlib.import_module(module_name), name)
                )

    def test_configs_build_through_the_selected_implementation(self):
        for implementation in (
            transformer.TransformerEncoderLayer,
            transformer.TransformerDecoderLayer,
            transformer.TransformerEncoderBlockLayer,
            transformer.TransformerDecoderBlockLayer,
            transformer.FeedForward,
            transformer.SwiGLUFeedForward,
        ):
            with self.subTest(implementation=implementation.__name__):
                config = getattr(transformer, f"{implementation.__name__}Config")()
                self.assertIs(config.registry_owner(), implementation)

    def test_sequence_expansion_exports_have_their_own_component_owner(self):
        expected_owners = {
            "SequenceExpansion": "emperor.transformer.sequence_expansion._model",
            "SequenceExpansionConfig": "emperor.transformer.sequence_expansion._config",
            "SequenceExpansionRecord": "emperor.transformer.sequence_expansion._state",
            "SequenceExpansionResult": "emperor.transformer.sequence_expansion._state",
        }
        self.assertEqual(sequence_expansion.__all__, tuple(expected_owners))
        for name, owner in expected_owners.items():
            with self.subTest(name=name):
                exported = getattr(sequence_expansion, name)
                self.assertEqual(exported.__module__, owner)
                self.assertIs(exported, getattr(transformer, name))

    def test_layer_configs_do_not_own_causality(self):
        for config_type in (
            transformer.TransformerEncoderLayerConfig,
            transformer.TransformerDecoderLayerConfig,
        ):
            with self.subTest(config_type=config_type.__name__):
                field_names = {field.name for field in dataclasses.fields(config_type)}
                self.assertNotIn("causal_attention_mask_flag", field_names)

    def test_decoder_state_fields_match_execution_contract(self):
        from emperor.transformer import TransformerDecoderLayerState

        self.assertEqual(
            {field.name for field in dataclasses.fields(TransformerDecoderLayerState)},
            {
                "hidden",
                "loss",
                "halting_state",
                "residual_state",
                "target_key_padding_mask",
                "target_attention_mask",
                "encoder_output",
                "encoder_padding_mask",
                "cross_attention_mask",
                "controller_state",
                "sequence_expansions",
                "_expansion_position_offset",
            },
        )

    def test_mirrored_stack_is_exported_from_the_layer_interface(self):
        from emperor.layers import MirroredLayerStack

        self.assertIn("MirroredLayerStack", layers.__all__)
        self.assertIn("MirroredLayerStackConfig", layers.__all__)
        self.assertEqual(
            MirroredLayerStack.__module__,
            "emperor.layers._stack.mirrored",
        )
        self.assertEqual(
            layers.MirroredLayerStackConfig.__module__,
            "emperor.layers._config",
        )

    def test_removed_modules_do_not_exist(self):
        package_root = Path(transformer.__file__).resolve().parent
        for relative_path in (
            "_feed_forward.py",
            "_feed_forward_validation.py",
            "_layers.py",
            "_soft_moe_config.py",
            "_validation.py",
            "_stacks.py",
            "_submodule_configuration.py",
            "_options/__init__.py",
            "_options/config_adapter.py",
            "_options/overrides.py",
            "_options/records.py",
        ):
            with self.subTest(relative_path=relative_path):
                self.assertFalse((package_root / relative_path).exists())


if __name__ == "__main__":
    unittest.main()
