"""Generate bounded text from a new prompt or recorded token boundaries."""

from typing import TYPE_CHECKING, Protocol

import torch
from torch import Tensor

from emperor.embedding.hierarchical.decoder import (
    ByteGenerationOptions,
    ByteTokenGenerationOutput,
)

from ._records import HierarchicalTextGenerationOutput
from ._text import HierarchicalTextCodec

if TYPE_CHECKING:
    from ._validation import HierarchicalLanguageModelValidator

    class _GenerateToken(Protocol):
        def __call__(
            self,
            completed_tokens: list[bytes],
            *,
            prefix: bytes,
            max_new_bytes: int,
            options: ByteGenerationOptions,
            generator: torch.Generator | None,
        ) -> ByteTokenGenerationOutput: ...


class TextGeneration:
    """Own a single invocation's prompt, token boundaries and random stream."""

    def __init__(
        self,
        prompt: str | HierarchicalTextGenerationOutput,
        *,
        prompt_is_complete: bool,
        max_token_bytes: int,
        options: ByteGenerationOptions,
        validator: type["HierarchicalLanguageModelValidator"],
    ) -> None:
        if isinstance(prompt, HierarchicalTextGenerationOutput):
            validator.validate_continuation(prompt, prompt_is_complete)
            self._completed_tokens = list(prompt.completed_tokens)
            self._partial_token = prompt.partial_token
            self._prompt_bytes = prompt.data
            generator_state = prompt.generator_state
        else:
            self._completed_tokens, self._partial_token = self.__split_prompt(
                prompt, prompt_is_complete, max_token_bytes
            )
            self._prompt_bytes = prompt.encode("utf-8")
            generator_state = None
        self._options = options
        self._generator = self.__sampling_generator(options, generator_state)

    @staticmethod
    def __split_prompt(
        prompt: str, prompt_is_complete: bool, max_token_bytes: int
    ) -> tuple[list[bytes], bytes]:
        codec = HierarchicalTextCodec(max_token_bytes)
        completed = list(codec.split_text(prompt))
        partial = ""
        if completed and not prompt_is_complete and not completed[-1][-1].isspace():
            partial = completed.pop()
        return [word.encode("utf-8") for word in completed], partial.encode("utf-8")

    @staticmethod
    def __sampling_generator(
        options: ByteGenerationOptions, state: Tensor | None
    ) -> torch.Generator | None:
        if state is not None:
            return torch.Generator().set_state(state.cpu())
        if not options.do_sample and options.seed is None:
            return None
        seed = (
            options.seed
            if options.seed is not None
            else int(torch.randint(2**63 - 1, ()))
        )
        return torch.Generator().manual_seed(seed)

    def generate_tokens(
        self,
        generate_token: "_GenerateToken",
        *,
        max_new_tokens: int,
        max_new_bytes: int,
        sequence_length: int,
        roll_context: bool,
    ) -> HierarchicalTextGenerationOutput:
        generated_data = bytearray(self._prompt_bytes)
        generated_byte_count = 0
        generated_token_count = 0
        stop_reason = "token_budget"
        while generated_token_count < max_new_tokens:
            if generated_byte_count >= max_new_bytes:
                stop_reason = "byte_budget"
                break
            if not roll_context and len(self._completed_tokens) + 1 > sequence_length:
                stop_reason = "context_limit"
                break
            generated_token = generate_token(
                self._completed_tokens,
                prefix=self._partial_token,
                max_new_bytes=max_new_bytes - generated_byte_count,
                options=self._options,
                generator=self._generator,
            )
            generated_data.extend(generated_token.data[len(self._partial_token) :])
            generated_byte_count += generated_token.new_bytes
            self._partial_token = generated_token.data
            if generated_token.stop_reason != "end_of_token":
                stop_reason = generated_token.stop_reason
                break
            self._completed_tokens.append(self._partial_token)
            self._partial_token = b""
            generated_token_count += 1
        return HierarchicalTextGenerationOutput(
            bytes(generated_data),
            stop_reason,
            generated_byte_count,
            generated_token_count,
            tuple(self._completed_tokens),
            self._partial_token,
            self._generator.get_state() if self._generator is not None else None,
        )
