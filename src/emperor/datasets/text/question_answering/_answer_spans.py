from collections.abc import Callable, Sequence
from dataclasses import dataclass

from emperor.datasets.text._validation import QuestionAnsweringValidator


@dataclass(frozen=True)
class TokenSpan:
    start: int
    end: int


class AnswerSpanAligner:
    VALIDATOR = QuestionAnsweringValidator

    def __init__(
        self,
        tokenizer: Callable[[str], list[str]],
        context_length: int,
    ) -> None:
        self._tokenizer = tokenizer
        self._context_length = context_length

    def first_in_window(
        self,
        context: str,
        answer_starts: Sequence[int],
        answer_texts: Sequence[str],
    ) -> TokenSpan | None:
        self.VALIDATOR.validate_answer_counts(answer_starts, answer_texts)

        context_tokens = self._tokenizer(context)
        for answer_start, answer_text in zip(
            answer_starts,
            answer_texts,
            strict=True,
        ):
            span = self._align_answer(
                context,
                context_tokens,
                answer_start,
                answer_text,
            )
            if span is not None and span.end < self._context_length:
                return span

        return None

    def _align_answer(
        self,
        context: str,
        context_tokens: list[str],
        answer_start: int,
        answer_text: str,
    ) -> TokenSpan | None:
        answer_end = answer_start + len(answer_text)
        if not self._matches_source_span(
            context,
            answer_start,
            answer_end,
            answer_text,
        ):
            return None

        prefix_tokens = self._tokenizer(context[:answer_start])
        answer_tokens = self._tokenizer(context[answer_start:answer_end])
        suffix_tokens = self._tokenizer(context[answer_end:])
        if not answer_tokens:
            return None
        if prefix_tokens + answer_tokens + suffix_tokens != context_tokens:
            return None

        token_start = len(prefix_tokens)
        return TokenSpan(
            start=token_start,
            end=token_start + len(answer_tokens) - 1,
        )

    @staticmethod
    def _matches_source_span(
        context: str,
        answer_start: int,
        answer_end: int,
        answer_text: str,
    ) -> bool:
        return (
            0 <= answer_start < answer_end <= len(context)
            and context[answer_start:answer_end] == answer_text
        )
