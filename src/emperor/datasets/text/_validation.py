from collections.abc import Sequence

from emperor.datasets._validation import TokenSequenceValidator


class PairedTextValidator(TokenSequenceValidator):
    @staticmethod
    def validate_batch_size(batch_size: int) -> None:
        if batch_size <= 0:
            raise ValueError("batch_size must be positive.")

    @staticmethod
    def validate_sequence_length(sequence_length: int) -> None:
        if sequence_length <= 0:
            raise ValueError("sequence_length must be positive.")


class NaturalLanguageInferenceValidator(PairedTextValidator):
    @staticmethod
    def validate_class_index(label: int, class_count: int) -> None:
        if not 0 <= label < class_count:
            raise KeyError(label)


class SummarizationValidator(PairedTextValidator):
    @staticmethod
    def validate_token_boundaries(input_length: int, summary_length: int) -> None:
        if input_length < 2 or summary_length < 2:
            raise ValueError(
                "Documents and summaries require room for both <bos> and <eos>."
            )


class QuestionAnsweringValidator(PairedTextValidator):
    @staticmethod
    def validate_question_and_context_lengths(
        question_length: int, context_length: int
    ) -> None:
        if question_length <= 0 or context_length <= 0:
            raise ValueError("Question and context lengths must be positive.")

    @staticmethod
    def validate_answer_counts(
        answer_starts: Sequence[int], answer_texts: Sequence[str]
    ) -> None:
        if len(answer_starts) != len(answer_texts):
            raise ValueError(
                "answer_start and text must contain the same number of answers"
            )


class WikiTextSplitValidator:
    @staticmethod
    def validate_arrow_fingerprint(fingerprint: object) -> None:
        if not isinstance(fingerprint, str):
            raise ValueError("A raw WikiText split must have an Arrow fingerprint.")
