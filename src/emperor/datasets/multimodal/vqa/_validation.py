from emperor.datasets._validation import DataModuleValidator


class QuestionAdapterValidator(DataModuleValidator):
    @staticmethod
    def validate_question_batch_dimensions(
        batch_size: int, question_length: int, num_answer_classes: int
    ) -> None:
        if batch_size <= 0 or question_length <= 0 or num_answer_classes < 0:
            raise ValueError(
                "Batch and question lengths must be positive and the answer cap non-negative."
            )
