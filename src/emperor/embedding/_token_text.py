from collections.abc import Sequence
from typing import TYPE_CHECKING, cast

from torch import Tensor, nn

from emperor.embedding._validation import TokenTextValidator

if TYPE_CHECKING:
    from typing import Protocol

    class _Tokenizer(Protocol):
        def get_vocab_size(self, *, with_added_tokens: bool) -> int: ...
        def id_to_token(self, index: int) -> str: ...


class TokenTextAdapter(nn.Module):
    VALIDATOR = TokenTextValidator

    def __init__(
        self, vocabulary_size: int, max_token_bytes: int | None = None
    ) -> None:
        super().__init__()
        self.vocabulary_size = vocabulary_size
        self.max_token_bytes = max_token_bytes
        self.token_texts: tuple[str, ...] | None = None

    def bind(self, token_texts: Sequence[str]) -> None:
        self.VALIDATOR.validate_vocabulary(token_texts, self.vocabulary_size)
        self.VALIDATOR.validate_token_byte_lengths(token_texts, self.max_token_bytes)
        bound_token_texts = tuple(token_texts)
        self.VALIDATOR.validate_vocabulary_match(self.token_texts, bound_token_texts)
        self.token_texts = bound_token_texts

    def bind_datamodule(self, datamodule) -> None:
        vocabulary = getattr(datamodule, "vocab", None)
        if vocabulary is None:
            tokenizer = getattr(datamodule, "tokenizer", None)
            self.VALIDATOR.validate_prepared_tokenizer(tokenizer)
            tokenizer = cast("_Tokenizer", tokenizer)
            vocabulary_size = tokenizer.get_vocab_size(with_added_tokens=True)
            tokens = [tokenizer.id_to_token(index) for index in range(vocabulary_size)]
            self.bind(tokens)
            return
        self.VALIDATOR.validate_vocabulary_lookup(vocabulary)
        self.bind([vocabulary.lookup_token(index) for index in range(len(vocabulary))])

    def forward(self, input_ids: Tensor) -> list[list[str]]:
        self.VALIDATOR.validate_bound_vocabulary(self.token_texts)
        token_texts = cast("tuple[str,...]", self.token_texts)
        return [
            [token_texts[token_id] for token_id in token_id_row]
            for token_id_row in input_ids.detach().cpu().tolist()
        ]

    def get_extra_state(self):
        return {"schema_version": 1, "token_texts": self.token_texts}

    def set_extra_state(self, state) -> None:
        self.VALIDATOR.validate_checkpoint(state)
        if state["token_texts"] is not None:
            self.bind(state["token_texts"])
        else:
            self.VALIDATOR.validate_unbound_restore(self.token_texts)
