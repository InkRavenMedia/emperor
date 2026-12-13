from emperor.datasets.text.nli._adapter import NLIAdapter


class MultiNLI(NLIAdapter):
    vocab_size: int = 84659
    _source_name = "multi_nli"
    _validation_split = "validation_matched"
