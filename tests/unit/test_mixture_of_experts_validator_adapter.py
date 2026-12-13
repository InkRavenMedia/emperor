import unittest

import torch

from emperor.experts import (
    DenseMixtureOfExpertsConfig,
    SoftMixtureOfExpertsConfig,
    SparseTopKMixtureOfExpertsConfig,
)
from emperor.experts._validation.dense import DenseMixtureOfExpertsValidator
from emperor.experts._validation.mixture import MixtureOfExpertsValidator
from emperor.experts._variants.dense import DenseMixtureOfExperts


class TestMixtureOfExpertsValidatorAdapter(unittest.TestCase):
    def test_mixtures_specialize_the_shared_validator(self):
        validators = {
            config.registry_owner().VALIDATOR
            for config in (
                DenseMixtureOfExpertsConfig(),
                SparseTopKMixtureOfExpertsConfig(),
                SoftMixtureOfExpertsConfig(),
            )
        }
        self.assertEqual(len(validators), 3)
        for validator in validators:
            self.assertTrue(issubclass(validator, MixtureOfExpertsValidator))

    def test_construction_dispatches_through_substituted_validator(self):
        class TrackingValidator(DenseMixtureOfExpertsValidator):
            @staticmethod
            def validate_required_fields(cfg):
                raise RuntimeError("substituted construction validator was called")

        class TrackingExperts(DenseMixtureOfExperts):
            VALIDATOR = TrackingValidator

        with self.assertRaisesRegex(
            RuntimeError,
            "substituted construction validator was called",
        ):
            TrackingExperts(DenseMixtureOfExpertsConfig())

    def test_runtime_dispatches_through_substituted_validator(self):
        class RejectingValidator(DenseMixtureOfExpertsValidator):
            @classmethod
            def validate_forward_inputs(
                cls,
                model,
                input_batch,
                probabilities,
                indices,
                skip_mask,
            ):
                raise RuntimeError("substituted runtime validator was called")

        class RejectingExperts(DenseMixtureOfExperts):
            VALIDATOR = RejectingValidator

        model = RejectingExperts.__new__(RejectingExperts)
        torch.nn.Module.__init__(model)

        with self.assertRaisesRegex(
            RuntimeError,
            "substituted runtime validator was called",
        ):
            model(torch.ones(1, 3))


if __name__ == "__main__":
    unittest.main()
