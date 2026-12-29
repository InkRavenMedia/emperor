"""Translate configuration into a small, explicit set of sites before training."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from fnmatch import fnmatchcase
from typing import TYPE_CHECKING, cast

from torch import nn

from emperor.supervision._config import SupervisionConfig
from emperor.supervision._context import SupervisionSite
from emperor.supervision._options import (
    GradientOptions,
    MaskingScopeOptions,
    SupervisionOptions,
    TargetOptions,
    TeacherOptions,
)
from emperor.supervision._validation.binding import BindingValidator

if TYPE_CHECKING:
    from emperor.supervision._methods import MaskingConfig, TeacherConfig

SiteSettings = Mapping[SupervisionSite, Sequence[SupervisionConfig]]


@dataclass(frozen=True)
class Binding:
    site: SupervisionSite
    cfg: SupervisionConfig
    paths: tuple[str, ...]
    target_path: str | None = None

    @property
    def mask(self) -> MaskingConfig:
        assert self.cfg.mask_config is not None
        return self.cfg.mask_config

    @property
    def teacher(self) -> TeacherConfig:
        assert self.cfg.teacher_config is not None
        return self.cfg.teacher_config

    @property
    def local(self) -> bool:
        return self.mask.scope is MaskingScopeOptions.LOCAL

    @property
    def joint(self) -> bool:
        return self.teacher.gradient is GradientOptions.BOTH

    @property
    def decay(self) -> float | None:
        return (
            self.teacher.ema_decay
            if self.teacher.option is TeacherOptions.EMA
            else None
        )

    @property
    def target(self) -> TargetOptions:
        return getattr(self.cfg, "target", TargetOptions.CURRENT)

    @property
    def temporal(self) -> bool:
        return self.target not in (TargetOptions.CURRENT, TargetOptions.LABELS)

    @property
    def readout(self) -> bool:
        return self.cfg.option in (
            SupervisionOptions.CLASSIFICATION_CONSISTENCY,
            SupervisionOptions.IMPROVEMENT_PREDICTION,
            SupervisionOptions.AUXILIARY_TASK_DISCOVERY,
        )

    @property
    def identity(self) -> str:
        assert self.cfg.option is not None
        return f"{self.site.name.lower()}.{self.cfg.option.name.lower()}"

    @property
    def streams(self) -> tuple[str, ...]:
        if self.site is SupervisionSite.SLOT:
            return tuple(path + "#slots" for path in self.paths)
        return self.paths


class SiteSelection:
    """Discover explicit owner settings and select only requested module boundaries."""

    VALIDATOR = BindingValidator

    def __init__(self, encoder: nn.Module) -> None:
        self.modules = dict(
            cast("Iterator[tuple[str,nn.Module]]", encoder.named_modules())
        )
        self.sites: dict[SupervisionSite, list[str]] = {}
        roots: tuple[str, ...] = getattr(encoder, "supervision_roots", ())
        for path, module in self.modules.items():
            if roots and path and path.split(".", 1)[0] not in roots:
                continue
            site = self.__site(module)
            if site is not None:
                self.sites.setdefault(site, []).append(path)

    @staticmethod
    def __site(module: nn.Module) -> SupervisionSite | None:
        name = getattr(module, "supervision_site", None)
        if name is not None:
            return SupervisionSite[name]
        if isinstance(module, nn.Linear):
            return SupervisionSite.LINEAR
        return None

    def __select(self, site: SupervisionSite, pattern: str) -> tuple[str, ...]:
        if site is SupervisionSite.OUTPUT:
            return ("",) if pattern in ("*", "") else ()
        if site is SupervisionSite.SLOT:
            site = SupervisionSite.COMPRESSION
        candidates = self.sites.get(site, [])
        if site is SupervisionSite.LAYER:
            blocks = self.sites.get(SupervisionSite.BLOCK, [])
            candidates = blocks if pattern == "*" and blocks else [*blocks, *candidates]
        paths = [name for name in candidates if fnmatchcase(name, pattern)]
        if pattern == "*" and site is SupervisionSite.ROUTER:
            paths = [path for path in paths if self.__token_path(path)]
        if pattern == "*" and site is SupervisionSite.STACK:
            transformer_blocks = self.sites.get(SupervisionSite.BLOCK, [])
            if transformer_blocks:
                paths = [
                    path
                    for path in paths
                    if any(block.startswith(path + ".") for block in transformer_blocks)
                ]
        if pattern == "*" and site in (SupervisionSite.LAYER, SupervisionSite.STACK):
            # A transformer stack commonly contains inner projection stacks.
            # Shorthand applies to the outer stack, never to the patch extractor.
            paths = [
                path
                for path in paths
                if not path.startswith("patch.")
                and not any(
                    path != parent and (not parent or path.startswith(parent + "."))
                    for parent in paths
                )
            ]
        return tuple(paths)

    def bind(
        self,
        settings: SiteSettings,
        hidden_dim: int,
        num_classes: int | None,
        *,
        classifier: bool,
    ) -> tuple[Binding, ...]:
        bound: list[Binding] = []
        for site, configs in settings.items():
            for cfg in SupervisionConfig.resolve_many(
                tuple(configs), location=site.name
            ):
                paths = self.__select(site, cfg.path or "*")
                bound.append(
                    self.__binding(
                        site, cfg, paths, hidden_dim, num_classes, classifier
                    )
                )
        for site, paths in self.sites.items():
            # Stack and cluster builders copy one template into each child.
            # Keep their objective index and normalize over all children once.
            groups: list[tuple[int, SupervisionConfig, list[str]]] = []
            for path in paths:
                owner = getattr(self.modules[path], "cfg", None)
                configs = getattr(owner, "supervision_configs", None)
                if configs:
                    for index, cfg in enumerate(
                        SupervisionConfig.resolve_many(configs, location=path)
                    ):
                        for position, term, matching in groups:
                            if index == position and term == cfg:
                                matching.append(path)
                                break
                        else:
                            groups.append((index, cfg, [path]))
            for _, cfg, candidates in groups:
                matches = tuple(
                    path for path in candidates if fnmatchcase(path, cfg.path or "*")
                )
                bound.append(
                    self.__binding(
                        site, cfg, matches, hidden_dim, num_classes, classifier
                    )
                )
        return tuple(bound)

    def __token_path(self, path: str) -> bool:
        parts = path.split(".")
        if parts[0] == "patch" or any(
            name in parts for name in ("entry_sampler", "terminal", "expert_modules")
        ):
            return False
        return not any(
            getattr(self.modules.get(".".join(parts[:index])), "supervision_site", None)
            == "ROUTER"
            for index in range(1, len(parts))
        )

    def __width(self, path: str, fallback: int) -> int:
        if not path:
            return fallback
        module = self.modules[path]
        owner = getattr(module, "cfg", None)
        return (
            getattr(module, "out_features", None)
            or getattr(module, "output_dim", None)
            or getattr(owner, "output_dim", None)
            or fallback
        )

    def __binding(
        self,
        site: SupervisionSite,
        cfg: SupervisionConfig,
        paths: tuple[str, ...],
        hidden_dim: int,
        num_classes: int | None,
        classifier: bool,
    ) -> Binding:
        target_path = None
        if cfg.target_path is not None:
            targets = self.__select(site, cfg.target_path)
            self.VALIDATOR.validate_path_pair(paths, targets)
            target_path = targets[0]
        locations = paths if target_path is None else (*paths, target_path)
        widths = {path: self.__width(path, hidden_dim) for path in locations}
        for path in locations:
            self.VALIDATOR.validate_token_path(site, path, self.__token_path(path))
        self.VALIDATOR.validate_widths(cfg, site, widths, hidden_dim, num_classes)
        width = next(iter(widths.values()), hidden_dim)
        effective = replace(
            cfg, input_dim=width, num_classes=cfg.num_classes or num_classes
        )
        binding = Binding(site, effective, paths, target_path)
        self.VALIDATOR.validate(binding, self.modules, self.sites, classifier)
        return binding
