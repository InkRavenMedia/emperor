"""Transfer a Soft MoE to a freshly constructed model with more experts."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from copy import deepcopy
from functools import partial
from typing import TYPE_CHECKING, cast

import torch
from torch import Tensor, nn

from emperor._validation import ConfigurationVisit
from emperor.experts._config import SoftMixtureOfExpertsConfig
from emperor.experts._validation.expansion import SoftExpertExpansionValidator
from emperor.layers import LayerStack, LayerStackConfig
from emperor.linears import LinearAbstract

if TYPE_CHECKING:
    from emperor.experts._routing.soft import SoftMoERouter


class SoftExpertLayout:
    """Find feed-forward and attention experts by owner, preserving module paths."""

    def __init__(self, model: nn.Module) -> None:
        from emperor.experts._routing.soft import SoftMoERouter
        from emperor.experts._variants.soft import SoftExperts

        self.model = model
        self.routers: dict[str, SoftMoERouter] = {}
        self.groups: dict[str, SoftExperts] = {}
        modules = cast(Iterator[tuple[str, nn.Module]], model.named_modules())
        self.module_types: dict[str, type[nn.Module]] = {}
        for path, module in modules:
            self.module_types[path] = type(module)
            if isinstance(module, SoftMoERouter):
                self.routers[path] = module
            elif isinstance(module, SoftExperts):
                self.groups[path] = module

    @property
    def count(self) -> int:
        return next(iter(self.routers.values())).num_experts

    @staticmethod
    def projection(router: SoftMoERouter) -> LinearAbstract:
        stack = cast(LayerStack, router.router.model)
        return cast(LinearAbstract, stack.layers[-1].model)

    def projection_slots(self) -> dict[int, int]:
        slots: dict[int, int] = {}
        for router in self.routers.values():
            for value in self.projection(router).parameters():
                slots[id(value)] = router.slots_per_expert
        return slots

    def normalized_configuration(self, original_count: int) -> object:
        configuration = deepcopy(getattr(self.model, "cfg", None))
        for visit in ConfigurationVisit.walk(
            configuration, "model", resolve_boundaries=False
        ):
            mixture = visit.config
            if not isinstance(mixture, SoftMixtureOfExpertsConfig):
                continue
            mixture.num_experts = original_count
            router = mixture.router_config
            if router is None:
                continue
            if router.num_experts is not None:
                router.num_experts = original_count
            width = original_count * cast(int, mixture.slots_per_expert)
            if router.output_dim is not None:
                router.output_dim = width
            if (
                isinstance(router.model_config, LayerStackConfig)
                and router.model_config.output_dim is not None
            ):
                router.model_config.output_dim = width
        return configuration


class SoftExpertExpansion:
    """Initialize a candidate with a uniform, strictly larger Soft MoE count.

    Only the requested experts and their slots are allocated by the model config.
    No modules or parameters are swapped during transfer. Call at a boundary
    before the candidate's first forward and before creating its optimizer.
    """

    VALIDATOR = SoftExpertExpansionValidator

    @staticmethod
    def configured_counts(source: object) -> set[int | None]:
        """Return the Soft MoE widths declared by a transfer source."""
        return {
            visit.config.num_experts
            for visit in ConfigurationVisit.walk(
                source, "model", resolve_boundaries=False
            )
            if isinstance(visit.config, SoftMixtureOfExpertsConfig)
        }

    @classmethod
    @torch.no_grad()
    def initialize(
        cls, source: nn.Module, candidate: nn.Module, *, copy_from: int | None = None
    ) -> int:
        """Return the original count. Seed every added expert from that same set.

        A zero-based copy_from selects one expert. By default floating parameters
        and buffers use the elementwise mean and counters inherit expert zero.
        """
        old, new = cls.__layout(source), cls.__layout(candidate)
        cls.VALIDATOR.validate_pair(old, new, copy_from)
        source_state = source.state_dict(keep_vars=True)
        target_state = candidate.state_dict(keep_vars=True)
        projection_slots = old.projection_slots()
        cls.VALIDATOR.validate_state(
            old, new, source_state, target_state, projection_slots
        )

        for name, value in source_state.items():
            destination = target_state[name]
            if value.shape == destination.shape:
                destination.copy_(value)
                continue
            # Scorer columns are expert-major and slot-minor. Flattened
            # hypernetwork outputs have one such block per generated matrix row.
            slots = projection_slots[id(value)]
            original = value.unflatten(-1, (-1, old.count, slots))
            expanded = destination.unflatten(-1, (-1, new.count, slots))
            expanded[..., : old.count, :].copy_(original)
            seed = cls.__seed(original.unbind(-2), copy_from)
            expanded[..., old.count :, :].copy_(seed.unsqueeze(-2))

        for path, group in old.groups.items():
            originals = [expert.state_dict() for expert in group]
            additions = [
                expert.state_dict() for expert in new.groups[path][old.count :]
            ]
            for name in originals[0]:
                values = tuple(state[name] for state in originals)
                seed = cls.__seed(values, copy_from)
                for state in additions:
                    state[name].copy_(seed)
        return old.count

    @staticmethod
    def __seed(values: tuple[Tensor, ...], copy_from: int | None) -> Tensor:
        if copy_from is not None:
            return values[copy_from]
        if not values[0].is_floating_point():
            return values[0]
        stacked = torch.stack(values)
        if stacked.dtype in (torch.float16, torch.bfloat16):
            stacked = stacked.float()
        mean = stacked.mean(dim=0)
        # A sum can overflow even when all inputs and their true mean are finite.
        if not torch.isfinite(mean).all():
            scale = stacked.abs().amax(dim=0).clamp_min(1)
            mean = (stacked / scale).mean(dim=0) * scale
        return mean

    @classmethod
    def set_contribution(
        cls, candidate: nn.Module, old_experts: int, alpha: float
    ) -> None:
        """Bound total new slot mass by alpha in (0, 1]. Reapply after reload.

        This is a fixed policy until the next explicit call. At one the ordinary
        full-width softmax runs with no additional work.
        """
        cls.bind_contribution(candidate, old_experts)(alpha)

    @classmethod
    def bind_contribution(
        cls, candidate: nn.Module, old_experts: int
    ) -> Callable[[float], None]:
        """Bind one validated topology for an introduction schedule."""
        layout = cls.__layout(candidate)
        return partial(
            cls._apply_contribution, tuple(layout.routers.values()), old_experts
        )

    @classmethod
    def _apply_contribution(
        cls, routers: tuple[SoftMoERouter, ...], old_experts: int, alpha: float
    ) -> None:
        cls.VALIDATOR.validate_contribution(routers[0].num_experts, old_experts, alpha)
        for router in routers:
            router.expert_contribution = None if alpha == 1 else (old_experts, alpha)

    @classmethod
    def __layout(cls, model: nn.Module) -> SoftExpertLayout:
        cls.VALIDATOR.validate_module(model)
        layout = SoftExpertLayout(model)
        cls.VALIDATOR.validate_layout(layout)
        return layout
