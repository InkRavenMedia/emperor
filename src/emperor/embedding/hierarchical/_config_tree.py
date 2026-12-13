"""Field-by-field traversal of hierarchical byte submodels."""

from collections.abc import Iterator
from dataclasses import dataclass, fields

from emperor.config import ConfigBase


@dataclass(frozen=True, slots=True)
class ByteConfigTree:
    """A subtree rooted at a named configuration or optional child."""

    config: object
    path: str

    def optional_child(self, name: str) -> "ByteConfigTree":
        return ByteConfigTree(getattr(self.config, name, None), f"{self.path}.{name}")

    def items(self) -> Iterator[tuple[str, ConfigBase]]:
        if not isinstance(self.config, ConfigBase):
            return
        yield self.path, self.config
        for field in fields(self.config):
            child = getattr(self.config, field.name)
            yield from ByteConfigTree(child, f"{self.path}.{field.name}").items()
