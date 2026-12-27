from collections.abc import Sequence
from typing import cast


class TokenTextValidator:
    @staticmethod
    def validate_vocabulary(token_texts: object, vocabulary_size: int) -> None:
        if isinstance(token_texts, (str, bytes)) or not isinstance(
            token_texts, Sequence
        ):
            raise TypeError(
                "Token vocabulary must be a sequence of token strings in ID order."
            )
        entries = cast("Sequence[object]", token_texts)
        if len(entries) != vocabulary_size:
            raise ValueError(
                f"Token vocabulary must contain exactly {vocabulary_size} entries."
            )
        if any(type(token) is not str for token in entries):
            raise TypeError("Every token vocabulary entry must be an exact str.")

    @staticmethod
    def validate_token_byte_lengths(
        token_texts: Sequence[str], max_token_bytes: int | None
    ) -> None:
        if max_token_bytes is None:
            return
        for token_text in token_texts:
            byte_count = len(token_text.encode("utf-8", "surrogatepass"))
            if byte_count > max_token_bytes:
                raise ValueError(
                    f"Vocabulary token {token_text!r} has {byte_count} bytes; "
                    f"the hierarchical embedding supports {max_token_bytes}."
                )

    @staticmethod
    def validate_vocabulary_match(
        previous: tuple[str, ...] | None, bound_token_texts: tuple[str, ...]
    ) -> None:
        if previous is not None and previous != bound_token_texts:
            raise ValueError(
                "Token vocabulary differs from the bound/checkpoint vocabulary."
            )

    @staticmethod
    def validate_prepared_tokenizer(tokenizer: object) -> None:
        if tokenizer is None:
            raise ValueError(
                "Text-based embedding requires a prepared datamodule vocabulary or tokenizer."
            )

    @staticmethod
    def validate_vocabulary_lookup(vocabulary: object) -> None:
        if not hasattr(vocabulary, "lookup_token"):
            raise TypeError(
                "Datamodule vocabulary must expose token strings in ID order."
            )

    @staticmethod
    def validate_bound_vocabulary(token_texts: tuple[str, ...] | None) -> None:
        if token_texts is None:
            raise ValueError(
                "Contextual embedding token vocabulary is unbound. Call "
                "model.set_token_vocabulary(tokens_in_id_order) for standalone use; "
                "Trainer setup binds the datamodule vocabulary automatically."
            )

    @staticmethod
    def validate_checkpoint(state: object) -> None:
        if not isinstance(state, dict) or set(cast("dict[object,object]", state)) != {
            "schema_version",
            "token_texts",
        }:
            raise ValueError("Invalid contextual token vocabulary checkpoint state.")
        version = cast("dict[str,object]", state)["schema_version"]
        if type(version) is not int or version != 1:
            raise ValueError(
                "Unsupported contextual token vocabulary checkpoint schema."
            )

    @staticmethod
    def validate_unbound_restore(token_texts: tuple[str, ...] | None) -> None:
        if token_texts is not None:
            raise ValueError(
                "Cannot restore an unbound vocabulary over a bound vocabulary."
            )
