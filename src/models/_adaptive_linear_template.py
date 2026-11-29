from __future__ import annotations

from copy import deepcopy
from dataclasses import fields
from typing import TYPE_CHECKING

from emperor.augmentations.adaptive_parameters import AdaptiveLinearLayerConfig
from emperor.config import ConfigBase

if TYPE_CHECKING:
    from emperor.nn import Module


class AdaptiveLinearLayerTemplateConfig(AdaptiveLinearLayerConfig):
    """Construct a concrete configuration when the owning layer supplies dimensions."""

    def build(self, overrides: ConfigBase | None = None) -> Module:
        concrete = self.__resolve_for_layer(overrides)
        adaptive_layer = concrete.build()
        return adaptive_layer

    def __resolve_for_layer(
        self, overrides: ConfigBase | None
    ) -> AdaptiveLinearLayerConfig:
        template = deepcopy(self)
        if overrides is not None:
            template.update(deepcopy(overrides))
        return AdaptiveLinearLayerConfig(
            **{field.name: getattr(template, field.name) for field in fields(template)}
        )
