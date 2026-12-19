"""Shared constructor registry for typed adaptive projection controls."""

from enum import Enum
from functools import cache

from emperor.augmentations import adaptive_parameters
from emperor.config import ConfigBase
from emperor.linears import LinearLayerConfig


@cache
def adaptive_config_types() -> dict[str, type]:
    import emperor.compression as compression
    import emperor.experts as experts
    import emperor.halting as halting
    import emperor.layers as layers
    import emperor.memory as memory
    import emperor.sampler as sampler

    modules = (
        adaptive_parameters,
        compression,
        experts,
        halting,
        layers,
        memory,
        sampler,
    )
    return {
        name: cls
        for module in modules
        for name in module.__all__
        if isinstance(cls := getattr(module, name), type)
        and issubclass(cls, (ConfigBase, Enum))
    } | {"LinearLayerConfig": LinearLayerConfig}
