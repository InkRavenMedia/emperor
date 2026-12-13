from emperor.datasets.text.classification._csv import CsvClassification


class DBpedia(CsvClassification):
    vocab_size: int = (
        193397  # approximate DBpedia vocab size with basic_english tokenizer
    )
    num_classes: int = 14
    flattened_input_dim: int = vocab_size
    sequence_length: int = 128

    _source_name = "DBpedia"
    _labels = (
        "Company",
        "Educational Institution",
        "Artist",
        "Athlete",
        "Office Holder",
        "Mean of Transportation",
        "Building",
        "Natural Place",
        "Village",
        "Animal",
        "Plant",
        "Album",
        "Film",
        "Written Work",
    )

    def __init__(
        self,
        batch_size: int = 64,
        sequence_length: int = 128,
    ) -> None:
        super().__init__(batch_size, sequence_length)
