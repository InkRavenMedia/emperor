from enum import Enum
from functools import cache
from types import ModuleType

from emperor.augmentations import adaptive_parameters
from emperor.config import ConfigBase
from emperor.linears import LinearLayerConfig


def _exported_types(*modules: ModuleType) -> dict[str, type]:
    return {
        name: cls
        for module in modules
        for name in module.__all__
        if isinstance(cls := getattr(module, name), type)
        and issubclass(cls, (ConfigBase, Enum))
    }


@cache
def supervision_config_types() -> dict[str, type]:
    import emperor.supervision as supervision

    return _exported_types(supervision)


@cache
def adaptive_config_types() -> dict[str, type]:
    import emperor.compression as compression
    import emperor.experts as experts
    import emperor.halting as halting
    import emperor.layers as layers
    import emperor.memory as memory
    import emperor.sampler as sampler

    return (
        _exported_types(
            adaptive_parameters,
            compression,
            experts,
            halting,
            layers,
            memory,
            sampler,
        )
        | supervision_config_types()
        | {"LinearLayerConfig": LinearLayerConfig}
    )


@cache
def recurrent_config_types() -> dict[str, type]:
    import emperor.attention as attention
    import emperor.embedding.absolute as absolute
    import emperor.embedding.relative as relative
    import emperor.linears as linears
    import emperor.parametric as parametric
    import emperor.transformer as transformer
    from models._adaptive_linear_template import AdaptiveLinearLayerTemplateConfig
    from models._recurrent_projection import (
        RecurrentProjectionModelConfig,
        RecurrentProjectionModelOptions,
    )

    return (
        adaptive_config_types()
        | _exported_types(
            attention, absolute, relative, linears, parametric, transformer
        )
        | {
            "AdaptiveLinearLayerTemplateConfig": AdaptiveLinearLayerTemplateConfig,
            "RecurrentProjectionModelConfig": RecurrentProjectionModelConfig,
            RecurrentProjectionModelOptions.__name__: RecurrentProjectionModelOptions,
            "RecurrentProjectionModelOptions": RecurrentProjectionModelOptions,
        }
    )
