from emperor.datasets.text.classification._csv import CsvClassification


class YelpReviewFull(CsvClassification):
    vocab_size: int = (
        258935  # approximate YelpReviewFull vocab size with basic_english tokenizer
    )
    num_classes: int = 5
    flattened_input_dim: int = vocab_size
    sequence_length: int = 256

    _source_name = "YelpReviewFull"
    _labels = ("1 star", "2 stars", "3 stars", "4 stars", "5 stars")

    def __init__(
        self,
        batch_size: int = 64,
        sequence_length: int = 256,
    ) -> None:
        super().__init__(batch_size, sequence_length)
