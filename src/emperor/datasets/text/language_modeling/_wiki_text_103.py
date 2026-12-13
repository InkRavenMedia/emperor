from ._causal import WikiTextLanguageModeling


class WikiText103(WikiTextLanguageModeling):
    _subset = "wikitext-103-v1"
    vocab_size = 267735
    num_classes = vocab_size
    flattened_input_dim = vocab_size
