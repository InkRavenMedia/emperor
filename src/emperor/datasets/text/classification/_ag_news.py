from emperor.datasets.text.classification._csv import CsvClassification


class AgNews(CsvClassification):
    vocab_size: int = (
        95812  # approximate AG_NEWS vocab size with basic_english tokenizer
    )
    num_classes: int = 4
    flattened_input_dim: int = vocab_size
    sequence_length: int = 128

    _source_name = "AG_NEWS"
    _labels = ("World", "Sports", "Business", "Sci/Tech")

    def __init__(
        self,
        batch_size: int = 64,
        sequence_length: int = 128,
    ) -> None:
        super().__init__(batch_size, sequence_length)
