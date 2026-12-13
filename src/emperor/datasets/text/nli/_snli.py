from emperor.datasets.text.nli._adapter import NLIAdapter


class SNLI(NLIAdapter):
    vocab_size: int = 36635
    _source_name = "snli"
