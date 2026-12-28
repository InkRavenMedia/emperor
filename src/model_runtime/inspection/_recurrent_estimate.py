"""Bound transition counts and budget independent recurrent block allocations."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields
from typing import TYPE_CHECKING, cast

from emperor.config import ConfigBase
from model_runtime.inspection._reasoning_estimate import ReasoningEstimate
from model_runtime.inspection.errors import InspectionError

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    from emperor.augmentations.adaptive_parameters import (
        AdaptiveParameterAugmentationConfig,
    )
    from model_runtime.packages import InspectionConstructionLimits


@dataclass(frozen=True)
class RecurrentEstimate:
    limits: InspectionConstructionLimits
    supported: set[str]
    effective: Mapping[str, int | float]
    runtime_value: Callable[[str, str], object]
    adaptive_cost: Callable[[AdaptiveParameterAugmentationConfig, int, int], int]
    dense_allowance: int

    def total(self, width: int, template: int) -> int:
        from emperor.layers import (
            HierarchicalReasoningModelRecurrentConfig,
            RecurrentLayerConfig,
            TinyRecursiveModelRecurrentConfig,
        )

        estimate = template
        for key in self.supported:
            if not key.endswith("RECURRENT_COMPOSITION_OPTION"):
                continue
            prefix = key.removesuffix("COMPOSITION_OPTION")
            flag = prefix + "FLAG"
            if flag in self.supported and not self.runtime_value(flag, "recurrence"):
                continue
            option = self.runtime_value(key, "recurrence")
            variant_key = prefix + "VARIANT_CONFIG"
            if variant_key in self.supported:
                variant = self.runtime_value(variant_key, "reasoning option")
                if (
                    variant is None
                    and isinstance(option, type)
                    and issubclass(option, RecurrentLayerConfig)
                    and option is not RecurrentLayerConfig
                ):
                    variant = option()
                if isinstance(variant, RecurrentLayerConfig):
                    actual_width = self.effective.get(
                        "MODEL_DIM", self.effective.get("HIDDEN_DIM", width)
                    )
                    smooth = prefix + "SMOOTH_ITERATION_GROWTH_FLAG"
                    estimate += ReasoningEstimate(
                        self.limits,
                        self.effective,
                        self._block_estimate,
                        int(actual_width),
                        prefix,
                        self._sites(),
                        template,
                        smooth in self.supported
                        and self.runtime_value(smooth, "recurrence") is True,
                    ).total(variant)
            if option is TinyRecursiveModelRecurrentConfig:
                self._validate_transition_count(
                    prefix, "ANSWER_UPDATE_COUNT", "LATENT_UPDATES_PER_ANSWER_UPDATE"
                )
            if option is not HierarchicalReasoningModelRecurrentConfig:
                continue
            self._validate_transition_count(prefix, "HIGH_CYCLES", "LOW_CYCLES")
            # The original estimate includes one package backbone. Charge the
            # second copy only when both roles inherit it. Custom roles add
            # their own nested allocation budgets independently.
            estimate += self._role_allocations(prefix, width, template)
        return estimate

    def _sites(self) -> int:
        # A dense FFN width or a generator's internal size says nothing about
        # the number of sites or channels in a recurrent state.
        if "SEQUENCE_LENGTH" in self.effective:
            return int(self.effective["SEQUENCE_LENGTH"])
        if "IMAGE_PATCH_SIZE" not in self.effective:
            return 1
        from emperor.patch import PatchConfig

        height = int(self.effective["IMAGE_HEIGHT"])
        size = int(self.effective["IMAGE_PATCH_SIZE"])
        stride = int(self.effective.get("IMAGE_PATCH_STRIDE", size))
        cls = (
            "IMAGE_READOUT" not in self.supported
            or self.runtime_value("IMAGE_READOUT", "image readout") == "cls"
        )
        try:
            grid = PatchConfig.window_geometry(size, stride, class_token_flag=cls)
            return grid.sequence_length(height, height)
        except ValueError as error:
            raise InspectionError(str(error)) from error

    def _validate_transition_count(self, prefix: str, outer: str, inner: str) -> None:
        cycles = self.effective.get(prefix + outer, 1)
        updates = self.effective.get(prefix + inner, 1)
        count = cycles * (updates + 1)
        if count > self.limits.maximum_recurrent_steps:
            raise InspectionError(
                f"{prefix}transition count {count} exceeds the Inspection maximum "
                f"of {self.limits.maximum_recurrent_steps}."
            )

    def _role_allocations(self, prefix: str, width: int, template: int) -> int:
        common = [prefix + role + "_BLOCK_CONFIG" for role in ("HIGH", "LOW")]
        branches = [
            stage
            for stage in ("ENCODER_", "DECODER_")
            if stage + common[0] in self.supported
            and stage + prefix + "COMPOSITION_OPTION" not in self.supported
        ]
        estimate = 0
        inherits_both = False
        for branch in branches or [""]:
            inherited = 0
            for key in common:
                if key not in self.supported:
                    inherited += 1
                    continue
                block = self.runtime_value(branch + key, "recurrent block")
                if block is None and branch:
                    block = self.runtime_value(key, "recurrent block")
                if isinstance(block, ConfigBase):
                    estimate += self._block_estimate(block, width)
                else:
                    inherited += 1
            inherits_both |= inherited == 2
        return estimate + (template if inherits_both else 0)

    def _block_estimate(self, block: ConfigBase, width: int) -> int:
        from emperor.augmentations.adaptive_parameters import (
            AdaptiveParameterAugmentationConfig,
        )

        if isinstance(block, AdaptiveParameterAugmentationConfig):
            # Matrix banks share a scorer. Multiplying the scorer by the bank
            # size here would count a private generator per candidate matrix.
            return self.adaptive_cost(block, width, width)
        copies = 1
        children: list[ConfigBase] = []
        for field in fields(block):
            value = getattr(block, field.name)
            if type(value) is int and value > 0:
                self._validate_block_size(field.name, value)
                if field.name in {
                    "input_dim",
                    "output_dim",
                    "hidden_dim",
                    "model_dim",
                    "embedding_dim",
                    "stack_hidden_dim",
                    "generator_hidden_dim",
                }:
                    width = max(width, value)
                if field.name in {
                    "num_layers",
                    "num_experts",
                    "generator_depth",
                    "stack_num_layers",
                    "generator_num_layers",
                }:
                    copies *= value
            else:
                children.extend(self._child_blocks(value))
        # Depth and expert multiplicity apply to descendants, never siblings.
        nested = sum(self._block_estimate(child, width) for child in children)
        return copies * (nested or self.dense_allowance * max(1, width) * (width + 1))

    @classmethod
    def _child_blocks(cls, value: object) -> Iterator[ConfigBase]:
        if isinstance(value, ConfigBase):
            yield value
        elif isinstance(value, Mapping):
            for member in cast(Mapping[object, object], value).values():
                yield from cls._child_blocks(member)
        elif isinstance(value, (tuple, list)):
            for child in cast(Sequence[object], value):
                yield from cls._child_blocks(child)

    def _validate_block_size(self, name: str, value: int) -> None:
        maximum = self.limits.maximum_for(name)
        if name in {"generator_depth", "stack_num_layers", "generator_num_layers"}:
            maximum = self.limits.maximum_layer_count
        if name in {"stack_hidden_dim", "generator_hidden_dim"}:
            maximum = self.limits.maximum_hidden_dimension
        if maximum is not None and value > maximum:
            raise InspectionError(
                f"Recurrent block field '{name}' value {value} exceeds "
                f"the Inspection maximum of {maximum}."
            )
