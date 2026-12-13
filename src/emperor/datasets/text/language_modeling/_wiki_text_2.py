from ._causal import WikiTextLanguageModeling


class WikiText2(WikiTextLanguageModeling):
    _subset = "wikitext-2-v1"
    vocab_size = 28782
    num_classes = vocab_size
    flattened_input_dim = vocab_size
