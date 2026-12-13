from emperor.datasets.text.question_answering._adapter import (
    QuestionAnsweringAdapter,
    SQuADv1Dataset,
)


class SQuADv1(QuestionAnsweringAdapter):
    vocab_size: int = 87599  # approximate SQuAD v1 vocab size
    _source_name = "squad"
    _item_dataset_type = SQuADv1Dataset
