import unittest
from contextvars import Context
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Literal

import torch

from emperor._validation import (
    AdaptiveGroupingTraversal,
    RecurrentSequenceLayout,
    RecurrentSlotLayout,
    ValidatorBase,
)
from emperor.config import ConfigBase


class RecurrentSlotLayoutTests(unittest.TestCase):
    def test_ambiguous_layout_uses_the_substituted_validator(self):
        class RejectingValidator(RecurrentSlotLayout.VALIDATOR):
            @staticmethod
            def validate_batch_axis(batch_first):
                raise RuntimeError("batch axis")

        class RejectingLayout(RecurrentSlotLayout):
            VALIDATOR = RejectingValidator

        hidden = torch.empty(3, 3, 2)
        self.assertFalse(RejectingLayout.resolve_batch_first(hidden, False, 3))
        with self.assertRaisesRegex(RuntimeError, "batch axis"):
            RejectingLayout.resolve_batch_first(hidden, None, 3)

    def test_recurrent_mask_checks_preserve_input_and_accept_only_zero_and_negative_infinity(
        self,
    ):
        mask = torch.tensor([[0.0, -torch.inf], [0.0, 0.0]])
        original = mask.clone()
        validator = RecurrentSequenceLayout.VALIDATOR
        self.assertIsNone(validator.validate_attention_mask_shape(mask, 2))
        self.assertIsNone(validator.validate_mask_values(mask, mask.isneginf()))
        state = SimpleNamespace(hidden=torch.empty(2, 2, 1), key_padding_mask=mask)
        padding = RecurrentSequenceLayout(state).token_padding_mask()
        self.assertTrue(torch.equal(padding, mask.isneginf()))
        self.assertTrue(torch.equal(mask, original))
        invalid = mask + 1
        with self.assertRaisesRegex(ValueError, "boolean or zero"):
            validator.validate_mask_values(invalid, invalid.isneginf())

    def test_scopes_restore_both_axes_after_failures_and_isolate_contexts(self):
        ambiguous = torch.empty(3, 3, 2)
        with RecurrentSlotLayout.bind(3, batch_first=False):
            self.assertIsNone(Context().run(RecurrentSlotLayout.current_length))
            self.assertFalse(
                RecurrentSlotLayout.resolve_batch_first(ambiguous, None, 3)
            )
            self.assertTrue(RecurrentSlotLayout.resolve_batch_first(ambiguous, True, 3))
            with self.assertRaisesRegex(RuntimeError, "inner"):
                with RecurrentSlotLayout.bind(5, batch_first=True):
                    self.assertEqual(RecurrentSlotLayout.current_length(), 5)
                    self.assertTrue(
                        RecurrentSlotLayout.resolve_batch_first(ambiguous, None, 3)
                    )
                    raise RuntimeError("inner")
            self.assertEqual(RecurrentSlotLayout.current_length(), 3)
            self.assertIs(RecurrentSlotLayout.current_batch_first(), False)
        self.assertIsNone(RecurrentSlotLayout.current_length())
        self.assertIsNone(RecurrentSlotLayout.current_batch_first())
        with self.assertRaisesRegex(ValueError, "batch axis"):
            RecurrentSlotLayout.resolve_batch_first(ambiguous, None, 3)
        with RecurrentSlotLayout.bind(2):
            self.assertIsNone(RecurrentSlotLayout.current_batch_first())
            self.assertTrue(
                RecurrentSlotLayout.resolve_batch_first(torch.empty(2, 5, 1), None, 3)
            )
            self.assertFalse(
                RecurrentSlotLayout.resolve_batch_first(torch.empty(5, 2, 1), None, 3)
            )
            self.assertFalse(
                RecurrentSlotLayout.resolve_batch_first(torch.empty(2, 1), True, 3)
            )


@dataclass
class ValidatorBaseTestConfig(ConfigBase):
    required_value: int | None = None
    optional_value: int | None = None


@dataclass
class ValidatorTypeMatrixConfig(ConfigBase):
    direct_integer: int = 1
    optional_integer: int | None = None
    first_union_type: int | str | None = 2
    generic_values: list[int] | None = None


@dataclass
class ValidatorOptionalFirstConfig(ConfigBase):
    optional_first: int | None = None
    required_after_optional: int | None = 1


class ValidatorWithOptionalField(ValidatorBase):
    OPTIONAL_FIELDS = {"optional_value"}


class ValidatorWithOptionalFirst(ValidatorBase):
    OPTIONAL_FIELDS = {"optional_first"}


class _GroupingProbeValidator:
    @staticmethod
    def validate_grouping_configuration(config) -> None:
        pass


class _GroupingProbeOwner:
    VALIDATOR = _GroupingProbeValidator


class _GroupingOwnerWithoutValidator:
    pass


@dataclass
class _GroupingProbeConfig(ConfigBase):
    grouping_config: str | None = None
    scope: str = ""
    nested: object = None

    def _registry_owner(self) -> type:
        return _GroupingProbeOwner


@dataclass
class _ExplodingGroupingConfig(ConfigBase):
    def _registry_owner(self) -> type:
        raise RuntimeError("later config should not be visited")


@dataclass
class _UnsupportedGroupingOwnerConfig(ConfigBase):
    nested: object = None


@dataclass
class _GroupingConfigWithoutValidator(ConfigBase):
    grouping_config: str = "mean"
    nested: object = None

    def _registry_owner(self) -> type:
        return _GroupingOwnerWithoutValidator


class TestValidatorBase(unittest.TestCase):
    def test_subclass_optional_fields_drive_required_field_validation(self):
        cfg = ValidatorBaseTestConfig(required_value=1, optional_value=None)

        self.assertIsNone(ValidatorWithOptionalField.validate_required_fields(cfg))

    def test_required_field_validation_rejects_none(self):
        cfg = ValidatorBaseTestConfig(required_value=None, optional_value=1)

        with self.assertRaises(ValueError) as error:
            ValidatorWithOptionalField.validate_required_fields(cfg)
        self.assertEqual(
            str(error.exception),
            "required_value is required for ValidatorBaseTestConfig, received None",
        )

    def test_optional_field_does_not_stop_later_required_field_validation(self):
        cfg = ValidatorOptionalFirstConfig(
            optional_first=None,
            required_after_optional=None,
        )

        with self.assertRaises(ValueError) as error:
            ValidatorWithOptionalFirst.validate_required_fields(cfg)
        self.assertEqual(
            str(error.exception),
            "required_after_optional is required for "
            "ValidatorOptionalFirstConfig, received None",
        )

    def test_field_type_validation_dispatches_through_subclass(self):
        cfg = ValidatorBaseTestConfig(required_value="invalid", optional_value=None)

        with self.assertRaisesRegex(
            TypeError,
            "required_value must be int for ValidatorBaseTestConfig, got str",
        ):
            ValidatorWithOptionalField.validate_field_types(cfg)

    def test_field_type_validation_accepts_direct_optional_and_generic_annotations(
        self,
    ):
        cfg = ValidatorTypeMatrixConfig(
            direct_integer=3,
            optional_integer=4,
            first_union_type=5,
            generic_values=[6, 7],
        )

        self.assertIsNone(ValidatorBase.validate_field_types(cfg))

    def test_field_type_validation_skips_declared_optional_field_values(self):
        cfg = ValidatorBaseTestConfig(
            required_value=3,
            optional_value="ignored by subclass contract",
        )

        self.assertIsNone(ValidatorWithOptionalField.validate_field_types(cfg))

    def test_optional_field_does_not_stop_later_type_validation(self):
        cfg = ValidatorOptionalFirstConfig(
            optional_first=None,
            required_after_optional="invalid",
        )

        with self.assertRaises(TypeError) as error:
            ValidatorWithOptionalFirst.validate_field_types(cfg)
        self.assertEqual(
            str(error.exception),
            "required_after_optional must be int for "
            "ValidatorOptionalFirstConfig, got str",
        )

    def test_union_validation_uses_first_concrete_runtime_type(self):
        cfg = ValidatorTypeMatrixConfig(first_union_type="invalid")

        with self.assertRaisesRegex(
            TypeError,
            "first_union_type must be int for ValidatorTypeMatrixConfig, got str",
        ):
            ValidatorBase.validate_field_types(cfg)

    def test_extract_type_handles_direct_union_and_unsupported_annotations(self):
        self.assertIs(ValidatorBase._extract_type(int), int)
        self.assertIs(ValidatorBase._extract_type(int | None), int)
        self.assertIs(ValidatorBase._extract_type(type(None) | int), int)
        self.assertIs(ValidatorBase._extract_type(int | str | None), int)
        self.assertIs(ValidatorBase._extract_type(list[int]), list)
        self.assertIsNone(ValidatorBase._extract_type("int"))
        self.assertIsNone(
            ValidatorBase._extract_type(type(None) | Literal["unsupported"])
        )

    def test_integer_fields_reject_booleans_before_runtime_use(self):
        cfg = ValidatorBaseTestConfig(required_value=True, optional_value=None)

        with self.assertRaisesRegex(
            TypeError,
            "required_value must be int for ValidatorBaseTestConfig, got bool",
        ):
            ValidatorWithOptionalField.validate_field_types(cfg)

    def test_dimension_validation_rejects_non_positive_values(self):
        with self.assertRaisesRegex(
            ValueError,
            "width must be greater than 0, received 0",
        ):
            ValidatorBase.validate_dimensions(width=0)

    def test_dimension_validation_accepts_multiple_positive_values(self):
        self.assertIsNone(ValidatorBase.validate_dimensions(width=1, height=3))

    def test_adaptive_grouping_discovery_preserves_paths_cycles_and_predicates(
        self,
    ) -> None:
        first = _GroupingProbeConfig(
            grouping_config="mean",
            scope="sequence",
        )
        second = _GroupingProbeConfig(
            grouping_config="mean",
            scope="rows",
        )
        root = _GroupingProbeConfig()
        nested: dict[str, object] = {"root_cycle": root}
        nested["matches"] = (first, [second])
        root.nested = nested

        self.assertEqual(
            AdaptiveGroupingTraversal(root, root="Root").paths(),
            (
                "Root.nested['matches'][0]",
                "Root.nested['matches'][1][0]",
            ),
        )
        self.assertEqual(
            AdaptiveGroupingTraversal(root, root="Root").first_path(),
            "Root.nested['matches'][0]",
        )
        self.assertEqual(
            AdaptiveGroupingTraversal(root, root="Root").first_path(
                predicate=lambda config: config.scope == "rows"
            ),
            "Root.nested['matches'][1][0]",
        )

        cyclic_list: list[object] = []
        cyclic_list.append(cyclic_list)
        self.assertEqual(
            AdaptiveGroupingTraversal(cyclic_list, root="CyclicList").paths(),
            (),
        )

    def test_first_adaptive_grouping_discovery_stops_after_the_first_match(
        self,
    ) -> None:
        root = _GroupingProbeConfig(
            nested=[
                _GroupingProbeConfig(grouping_config="mean"),
                _ExplodingGroupingConfig(),
            ]
        )

        self.assertEqual(
            AdaptiveGroupingTraversal(root, root="Root").first_path(),
            "Root.nested[0]",
        )

    def test_adaptive_grouping_discovery_tolerates_unsupported_registry_owners(
        self,
    ) -> None:
        enabled = _GroupingProbeConfig(grouping_config="mean")
        cases = (
            (
                _UnsupportedGroupingOwnerConfig(nested=enabled),
                "Root.nested",
            ),
            (
                _GroupingConfigWithoutValidator(nested={"leaf": enabled}),
                "Root.nested['leaf']",
            ),
            (_UnsupportedGroupingOwnerConfig(), None),
        )

        for config, expected_path in cases:
            with self.subTest(config=type(config).__name__):
                self.assertEqual(
                    AdaptiveGroupingTraversal(config, root="Root").first_path(),
                    expected_path,
                )
