import unittest

from emperor.experiments import ExperimentTask


class TestExperimentTaskResolution(unittest.TestCase):
    def test_every_cli_label_resolves_to_the_exact_declared_owner(self) -> None:
        expected = (
            (
                ExperimentTask.IMAGE_CLASSIFICATION,
                1,
                "IMAGE_CLASSIFICATION",
                "image-classification",
                "Image Classification",
            ),
            (
                ExperimentTask.BERT_PRETRAINING,
                2,
                "BERT_PRETRAINING",
                "bert-pretraining",
                "Bert Pretraining",
            ),
            (
                ExperimentTask.TEXT_TRANSLATION,
                3,
                "TEXT_TRANSLATION",
                "text-translation",
                "Text Translation",
            ),
            (
                ExperimentTask.CAUSAL_LANGUAGE_MODELING,
                4,
                "CAUSAL_LANGUAGE_MODELING",
                "causal-language-modeling",
                "Causal Language Modeling",
            ),
            (
                ExperimentTask.JOINT_IMAGE_CLASSIFICATION,
                5,
                "JOINT_IMAGE_CLASSIFICATION",
                "joint-image-classification",
                "Joint Image Classification",
            ),
            (
                ExperimentTask.MIXED_IMAGE_CLASSIFICATION,
                6,
                "MIXED_IMAGE_CLASSIFICATION",
                "mixed-image-classification",
                "Mixed Image Classification",
            ),
            (
                ExperimentTask.MASKED_IMAGE_PRETRAINING,
                7,
                "MASKED_IMAGE_PRETRAINING",
                "masked-image-pretraining",
                "Masked Image Pretraining",
            ),
            (
                ExperimentTask.IMAGE_CLASSIFICATION_RECONSTRUCTION,
                8,
                "IMAGE_CLASSIFICATION_RECONSTRUCTION",
                "image-classification-reconstruction",
                "Image Classification Reconstruction",
            ),
        )

        self.assertEqual(tuple(ExperimentTask), tuple(row[0] for row in expected))
        for task, value, enum_name, cli_name, label in expected:
            with self.subTest(task=enum_name):
                self.assertEqual(task.value, value)
                self.assertEqual(task.name, enum_name)
                self.assertEqual(task.command_name, cli_name)
                self.assertEqual(task.label, label)
                for literal in (task, cli_name, enum_name, enum_name.title()):
                    self.assertIs(ExperimentTask.resolve(literal), task)
                    self.assertIs(ExperimentTask.resolve(literal), task)

        self.assertIsNone(ExperimentTask.resolve(None))
        for invalid in (" image-classification", "image-classification ", "unknown"):
            with (
                self.subTest(invalid=invalid),
                self.assertRaisesRegex(ValueError, "does not exist"),
            ):
                ExperimentTask.resolve(invalid)


if __name__ == "__main__":
    unittest.main()
