from __future__ import annotations

from collections.abc import Callable, Generator, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, fields
from typing import TYPE_CHECKING, Protocol, cast

from emperor._validation.layout import RecurrentSlotLayout
from emperor.config import ConfigBase

if TYPE_CHECKING:
    from torch import Tensor

    from emperor.transformer.sequence_expansion import SequenceExpansionConfig

    class _SequenceGrouping(Protocol):
        def validate_grouping_sequence_input(
            self,
            config: ConfigBase,
            *,
            sequence_length: int,
            input_order: str,
            path: str,
        ) -> None: ...

    class _GroupingOwner(Protocol):
        VALIDATOR: _SequenceGrouping

    class _ExpansionBlock(Protocol):
        sequence_expansion_config: SequenceExpansionConfig | None

    class _GroupedConfig(Protocol):
        grouping_config: object | None


@dataclass(frozen=True, slots=True)
class ConfigurationVisit:
    path: str
    config: ConfigBase
    expert_path: str | None
    row_scope: str
    restored_template: bool = False

    @property
    def validator(self) -> type | None:
        try:
            return getattr(self.config.registry_owner(), "VALIDATOR", None)
        except (AttributeError, NotImplementedError):
            return None

    @classmethod
    def expansions(
        cls, value: object, *, claim: bool = False
    ) -> list[SequenceExpansionConfig]:
        """Find declarations on blocks. Claim only private copies of child templates."""
        declarations: list[SequenceExpansionConfig] = []
        for visit in cls.walk(value, "transition", resolve_boundaries=False):
            expansion = getattr(visit.config, "sequence_expansion_config", None)
            if expansion is not None:
                if claim:
                    cast(
                        "_ExpansionBlock", visit.config
                    ).sequence_expansion_config = None
                declarations.append(expansion)
        return declarations

    @classmethod
    def walk(
        cls,
        value: object,
        path: str,
        ancestors: frozenset[int] = frozenset(),
        *,
        expert_path: str | None = None,
        row_scope: str = "",
        restored_template: bool = False,
        stop_at: type[ConfigBase] | None = None,
        resolve_boundaries: bool = True,
    ) -> Iterator[ConfigurationVisit]:
        identity = id(value)
        if identity in ancestors:
            return
        boundaries: Mapping[object, str] = {}
        children: Iterator[tuple[object, str, object]]
        if isinstance(value, ConfigBase):
            visit = cls(path, value, expert_path, row_scope, restored_template)
            yield visit
            if stop_at is not None and isinstance(value, stop_at):
                return
            if resolve_boundaries:
                boundaries = visit.__child_boundaries()
            children = (
                (field.name, f"{path}.{field.name}", getattr(value, field.name))
                for field in fields(value)
            )
        elif isinstance(value, dict):
            children = (
                (key, f"{path}[{key!r}]", item)
                for key, item in cast(dict[object, object], value).items()
            )
        elif isinstance(value, (list, tuple)):
            children = (
                (index, f"{path}[{index}]", item)
                for index, item in enumerate(
                    cast(list[object] | tuple[object, ...], value)
                )
            )
        else:
            return
        ancestors = ancestors | {identity}
        for key, child_path, child in children:
            boundary = boundaries.get(key)
            if boundary == "inactive":
                continue
            yield from cls.walk(
                child,
                child_path,
                ancestors,
                expert_path=child_path if boundary == "expert" else expert_path,
                row_scope=child_path if boundary else row_scope,
                restored_template=boundary == "restored_template",
                stop_at=stop_at,
                resolve_boundaries=resolve_boundaries,
            )

    def __child_boundaries(self) -> Mapping[object, str]:
        boundaries = getattr(self.validator, "grouping_child_boundaries", None)
        if callable(boundaries):
            return cast(Mapping[object, str], boundaries(self.config))
        return {}


class GroupingTraversalValidator:
    @staticmethod
    def validate_sequence_input(
        traversal: AdaptiveGroupingTraversal, *, sequence_length: int, input_order: str
    ) -> None:
        for path, augmentation in traversal.configs(direct_only=True):
            owner = cast("_GroupingOwner", augmentation.registry_owner())
            owner.VALIDATOR.validate_grouping_sequence_input(
                augmentation,
                sequence_length=sequence_length,
                input_order=input_order,
                path=path,
            )

    @staticmethod
    def validate_row_preservation(traversal: AdaptiveGroupingTraversal) -> None:
        scopes = {visit.row_scope for visit in traversal.visits()}
        if not scopes:
            return
        for visit in ConfigurationVisit.walk(traversal.config, traversal.root):
            if visit.row_scope not in scopes or visit.restored_template:
                continue
            validate = getattr(
                visit.validator, "validate_grouped_row_preservation", None
            )
            if callable(validate):
                validate(visit.config, path=visit.path)


@dataclass(frozen=True, slots=True)
class AdaptiveGroupingTraversal:
    VALIDATOR = GroupingTraversalValidator

    config: object
    root: str

    def visits(self) -> Iterator[ConfigurationVisit]:
        for visit in ConfigurationVisit.walk(self.config, self.root):
            candidate = visit.config
            if "grouping_config" not in candidate.__dataclass_fields__:
                continue
            validate = getattr(visit.validator, "validate_grouping_configuration", None)
            if callable(validate):
                validate(candidate)
                if cast("_GroupedConfig", candidate).grouping_config is not None:
                    yield visit

    def configs(
        self,
        *,
        predicate: Callable[[ConfigBase], bool] | None = None,
        direct_only: bool = False,
    ) -> Iterator[tuple[str, ConfigBase]]:
        for visit in self.visits():
            if direct_only and visit.expert_path is not None:
                continue
            if predicate is None or predicate(visit.config):
                yield visit.path, visit.config

    def paths(
        self,
        *,
        predicate: Callable[[ConfigBase], bool] | None = None,
        direct_only: bool = False,
    ) -> tuple[str, ...]:
        return tuple(
            path
            for path, _ in self.configs(predicate=predicate, direct_only=direct_only)
        )

    def first_path(
        self,
        *,
        predicate: Callable[[ConfigBase], bool] | None = None,
        direct_only: bool = False,
    ) -> str | None:
        matches = self.configs(predicate=predicate, direct_only=direct_only)
        return next((path for path, _ in matches), None)

    def validate_sequence_input(
        self, *, sequence_length: int, input_order: str
    ) -> None:
        self.VALIDATOR.validate_sequence_input(
            self, sequence_length=sequence_length, input_order=input_order
        )

    @contextmanager
    def bind_sequence_input(self, hidden: Tensor) -> Generator[None, None, None]:
        batch_first = RecurrentSlotLayout.current_batch_first() is not False
        sequence_length = hidden.size(-2 if batch_first else -3)
        with RecurrentSlotLayout.bind(sequence_length, batch_first=batch_first):
            self.validate_sequence_input(
                sequence_length=sequence_length,
                input_order="BATCH_FIRST" if batch_first else "SEQUENCE_FIRST",
            )
            yield

    def validate_row_preservation(self) -> None:
        self.VALIDATOR.validate_row_preservation(self)
