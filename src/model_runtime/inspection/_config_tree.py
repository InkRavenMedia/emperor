"""Traverse typed inspection settings without materializing model parameters."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import fields
from typing import Any, cast

from emperor.config import ConfigBase


class ConfigTree:
    @classmethod
    def entries(
        cls, config: ConfigBase, *, seen: set[int] | None = None
    ) -> Iterator[tuple[str, Any]]:
        # A shared owner has one set of predictors. Ordinary projection sizes
        # still count each use of a template, even when the object is shared.
        if seen is not None:
            if id(config) in seen:
                return
            seen.add(id(config))
        for field in fields(config):
            value = getattr(config, field.name)
            yield field.name, value
            if isinstance(value, ConfigBase):
                yield from cls.entries(value, seen=seen)
            elif isinstance(value, (tuple, list)):
                for item in cast(Sequence[object], value):
                    if isinstance(item, ConfigBase):
                        yield from cls.entries(item, seen=seen)

    @classmethod
    def sizes(cls, config: ConfigBase) -> Iterator[tuple[str, int]]:
        for name, value in cls.entries(config):
            if type(value) is int and value > 0:
                yield name, value
