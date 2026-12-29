from __future__ import annotations

from typing import TYPE_CHECKING, cast

from emperor.supervision._context import SupervisionSite
from emperor.supervision._options import (
    MaskingOptions,
    RelationOptions,
    SupervisionOptions,
)
from emperor.supervision._validation.batch import BatchValidator
from emperor.supervision._validation.cooperation import (
    ClusterSupervisionValidationMixin,
)
from emperor.supervision._validation.recurrence import (
    RecurrentSupervisionValidationMixin,
)

if TYPE_CHECKING:
    from torch import nn

    from emperor.compression import Compression
    from emperor.supervision._binding import Binding
    from emperor.supervision._config import SupervisionConfig
    from emperor.supervision._validation.recurrence import AnswerWindow


class SiteValidationMixin(RecurrentSupervisionValidationMixin):
    @staticmethod
    def validate_slot_budget(binding: Binding, capacity: int | None) -> None:
        if not binding.local:
            raise ValueError(
                "Slot supervision requires a local mask to preserve slot alignment."
            )
        if capacity is None:
            return
        mask = binding.mask
        # A partial mask of entire positions keeps at least one visible.
        minimum = 1
        if mask.option is not MaskingOptions.FEATURES and mask.ratio not in (0, 1):
            minimum = 2
        if binding.cfg.option is SupervisionOptions.RELATIONAL_DISTILLATION:
            relation = getattr(binding.cfg, "relation", None)
            minimum = 2 if relation is RelationOptions.COSINE else 3
        if capacity < minimum:
            raise ValueError(
                f"{binding.identity} at {binding.cfg.path} needs at least {minimum} unprotected slots, got at most {capacity}."
            )

    @staticmethod
    def validate_widths(
        cfg: SupervisionConfig,
        site: SupervisionSite,
        widths: dict[str, int],
        hidden_dim: int,
        num_classes: int | None,
    ) -> None:
        location = f"{site.name}.{cfg.option} at {cfg.path}"
        if len(set(widths.values())) > 1:
            raise ValueError(
                f"{location} requires one feature width across selected sites. Select narrower paths or separate terms."
            )
        if not widths:
            return
        width = next(iter(widths.values()))
        if cfg.input_dim is not None and cfg.input_dim != width:
            raise ValueError(
                f"{location} needs input_dim={width}, got {cfg.input_dim}."
            )
        if cfg.num_classes is not None and cfg.num_classes != num_classes:
            raise ValueError(
                f"{location} has num_classes={cfg.num_classes} but the task supplies {num_classes}."
            )
        if width != hidden_dim and cfg.option in (
            SupervisionOptions.CLASSIFICATION_CONSISTENCY,
            SupervisionOptions.IMPROVEMENT_PREDICTION,
            SupervisionOptions.AUXILIARY_TASK_DISCOVERY,
        ):
            raise ValueError(
                f"{location} has width {width}, but the classifier requires width {hidden_dim}."
            )

    @staticmethod
    def validate_single_schedule(binding: Binding) -> None:
        cfg = binding.cfg
        if (
            (binding.temporal and binding.target_path is None)
            or (cfg.steps is not None and set(cfg.steps) != {1})
            or (cfg.interval or 1) > 1
            or (cfg.event_weights is not None and not cfg.event_weights[0])
        ):
            raise ValueError(
                f"{binding.identity} at {cfg.path} has only one update. Select step 1, pair specific layers with target_path or use a recurrent site."
            )

        if binding.site is SupervisionSite.OUTPUT and (
            binding.local or binding.temporal
        ):
            raise ValueError(
                f"{binding.identity} requires a repeated or explicitly paired internal site."
            )


class BindingValidator(ClusterSupervisionValidationMixin, SiteValidationMixin):
    @classmethod
    def validate_compression(
        cls, binding: Binding, modules: dict[str, nn.Module], compressors: list[str]
    ) -> None:
        bypass = binding.cfg.option is SupervisionOptions.COMPRESSION_DISTILLATION
        for path in compressors:
            compressor = cast("Compression", modules[path])
            sequence = compressor.axis.name == "SEQUENCE"
            owner = path.rpartition(".")[0]
            if bypass:
                config = compressor.cfg
                if compressor.restoration_option.name != "DECOMPRESS":
                    raise ValueError(
                        f"{binding.identity} requires restoration to the same positions at {path}."
                    )
                if not sequence or config.requires_fixed_sequence:
                    raise ValueError(
                        f"{binding.identity} cannot bypass feature or fixed-layout compression at {path}."
                    )
            if (
                binding.site is SupervisionSite.SLOT
                and path in binding.paths
                and not sequence
            ):
                raise ValueError(
                    f"Local slot comparisons require sequence compression at {path}."
                )
            if not sequence:
                continue
            for name in (*binding.paths, binding.target_path):
                if not name or name == path or name == owner:
                    continue
                if name.startswith(owner + "."):
                    # With scheduled layer growth each block encloses the
                    # compressor and exposes its restored output to observers.
                    if (
                        getattr(modules[owner], "sequence_expansion", None) is not None
                        and name.startswith(owner + ".layers.")
                        and getattr(modules[name], "supervision_site", None) == "BLOCK"
                    ):
                        continue
                    if binding.local:
                        if (
                            binding.cfg.option
                            is SupervisionOptions.CLASSIFICATION_CONSISTENCY
                            and not compressor.cfg.prefix_tokens
                        ):
                            raise ValueError(
                                f"{binding.identity} at {name} has no protected class token inside {path}."
                            )
                        continue
                    raise ValueError(
                        f"{binding.identity} at {name} has no token alignment inside {path}. Use a local slot mask or compare after restoration."
                    )

        if binding.site is SupervisionSite.SLOT:
            capacity = max(
                cast("Compression", modules[path]).cfg.slot_budget
                for path in binding.paths
            )
            cls.validate_slot_budget(binding, capacity)

    @staticmethod
    def validate_token_path(site: SupervisionSite, path: str, aligned: bool) -> None:
        if not aligned:
            raise ValueError(
                f"{site.name} at {path} has no aligned token grid. Select a projection or a block with token identities."
            )

    @classmethod
    def validate_single_update(
        cls, binding: Binding, modules: dict[str, nn.Module]
    ) -> None:
        # The task encoder and its non-recurrent blocks are called once. A
        # custom encoder can legitimately reuse the same layer several times.
        if binding.site is not SupervisionSite.OUTPUT:
            if binding.site is SupervisionSite.NEURON or not getattr(
                modules[""], "single_pass_encoder", False
            ):
                return
            for path in binding.paths:
                parts = path.split(".")
                for i in range(1, len(parts) + 1):
                    parent = modules.get(".".join(parts[:i]))
                    if getattr(parent, "supervision_site", None) == "RECURRENT":
                        return
        cls.validate_single_schedule(binding)

    @staticmethod
    def validate_path_pair(sources: tuple[str, ...], targets: tuple[str, ...]) -> None:
        if len(sources) != 1 or len(targets) != 1 or sources[0] == targets[0]:
            raise ValueError(
                "Cross-layer supervision requires one source and one later target_path."
            )

    @classmethod
    def validate(
        cls,
        binding: Binding,
        modules: dict[str, nn.Module],
        sites: dict[SupervisionSite, list[str]],
        classifier: bool,
    ) -> None:
        cfg = binding.cfg
        site = binding.site
        if not binding.paths:
            raise ValueError(
                f"{binding.identity} matched no component for path {cfg.path!r}."
            )
        cls.validate_gradient_window(binding, modules)
        cls.validate_single_update(binding, modules)
        cls.validate_clusters(binding, modules)
        cls.validate_compression(
            binding, modules, sites.get(SupervisionSite.COMPRESSION, [])
        )
        if site is SupervisionSite.LINEAR and cfg.path == "*":
            raise ValueError(
                "A linear projection needs a named path to preserve token identity."
            )
        if (site is SupervisionSite.ROUTER) != (
            cfg.option is SupervisionOptions.SIMILARITY_PRESERVING_ROUTING
        ):
            raise ValueError("Similarity-preserving routing requires a router site.")
        if (
            cfg.option is SupervisionOptions.AUXILIARY_TASK_DISCOVERY
            and site is not SupervisionSite.OUTPUT
        ):
            raise ValueError("Task discovery requires a complete output batch.")
        if cfg.option is SupervisionOptions.COMPRESSION_DISTILLATION:
            if not sites.get(SupervisionSite.COMPRESSION) or site not in (
                SupervisionSite.OUTPUT,
                SupervisionSite.COMPRESSION,
                SupervisionSite.RECURRENT,
                SupervisionSite.NEURON,
                SupervisionSite.LAYER,
                SupervisionSite.BLOCK,
            ):
                raise ValueError(
                    "Compression distillation requires a compressor and restored positions."
                )
            # Siblings can execute before compression or on a separate path.
            # Only the compressor and its enclosing outputs guarantee restoration.
            for name in binding.paths:
                if name and not any(
                    path == name or path.startswith(name + ".")
                    for path in sites[SupervisionSite.COMPRESSION]
                ):
                    raise ValueError(
                        f"{binding.identity} at {name} needs a restored output of a compressor or its enclosing component."
                    )
        if cfg.option in (
            SupervisionOptions.CLASSIFICATION_CONSISTENCY,
            SupervisionOptions.AUXILIARY_TASK_DISCOVERY,
            SupervisionOptions.IMPROVEMENT_PREDICTION,
        ) and (
            not classifier or site in (SupervisionSite.SLOT, SupervisionSite.LINEAR)
        ):
            raise ValueError(
                f"{binding.identity} requires an aligned class token and classifier."
            )
        if site is SupervisionSite.ROUTER:
            for path in binding.paths:
                if getattr(modules[path], "num_experts", 0) < 2:
                    raise ValueError(
                        f"{binding.identity} at {path} needs at least two destinations."
                    )


class SupervisionPlanValidator(BatchValidator, SiteValidationMixin):
    """Use the same checks before model allocation and after resolving concrete paths."""

    @classmethod
    def validate_site(
        cls,
        bindings: tuple[Binding, ...],
        window: AnswerWindow | None,
        hidden_dim: int,
        num_classes: int | None,
        slot_budget: int | None,
    ) -> None:
        for binding in bindings:
            if binding.site is SupervisionSite.OUTPUT:
                if binding.cfg.path not in ("*", ""):
                    raise ValueError(
                        f"{binding.identity} cannot select {binding.cfg.path!r}. Omit path to use the completed output."
                    )
                cls.validate_widths(
                    binding.cfg, binding.site, {"": hidden_dim}, hidden_dim, num_classes
                )
                cls.validate_single_schedule(binding)
                if binding.readout and num_classes is None:
                    raise ValueError(
                        f"{binding.identity} requires an aligned class token and classifier."
                    )
            elif binding.site is SupervisionSite.SLOT:
                cls.validate_slot_budget(binding, slot_budget)
            elif window is None:
                cls.validate_single_schedule(binding)
            else:
                cls.validate_answer_schedule(binding, binding.paths[0], window)
