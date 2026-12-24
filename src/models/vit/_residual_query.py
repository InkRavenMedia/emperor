from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from types import ModuleType
from typing import Any, TypeVar

from emperor.config import ConfigBase
from emperor.layers import (
    AttentionResidualConfig,
    LayerStackConfig,
    RecurrentCompositionConfig,
    RecurrentLayerConfig,
    ResidualConfig,
)
from emperor.linears import LinearLayerConfig
from models._projection_model import ProjectionModelOptions
from models._recurrent_compression import SequenceResidualOptions
from models._residual_stack import ResidualStackSettings, build_residual_config
from models.vit._role_adaptive import (
    ResidualQueryAdaptiveOptions,
    adaptive_options,
    pop_role_adaptive,
)

_Block = TypeVar("_Block", bound=ConfigBase)


@dataclass(frozen=True, kw_only=True)
class QueryOptions:
    recurrent_residual_model_flag: bool = False
    recurrent_residual_share_model_flag: bool = False
    residual_query_model_option: ProjectionModelOptions | None = None
    residual_query_model_config: LayerStackConfig | LinearLayerConfig | None = None
    residual_query_adaptive_options: ResidualQueryAdaptiveOptions | None = None

    def validate_query(
        self, recurrent: bool, connection: type[ResidualConfig] | None
    ) -> None:
        generated_attention = (
            recurrent
            and connection is AttentionResidualConfig
            and self.recurrent_residual_model_flag
        )
        if self.recurrent_residual_share_model_flag and not generated_attention:
            raise ValueError(
                "recurrent_residual_share_model_flag requires recurrent_flag=True, "
                "AttentionResidualConfig and recurrent_residual_model_flag=True."
            )
        if self.residual_query_model_config is not None:
            if not generated_attention:
                raise ValueError(
                    "residual_query_model_config requires recurrent_flag=True, "
                    "AttentionResidualConfig and recurrent_residual_model_flag=True."
                )
            if self.residual_query_model_option is not None:
                raise ValueError(
                    "Choose either residual_query_model_config or residual_query_model_option."
                )
        if self.residual_query_model_option is not None and not generated_attention:
            raise ValueError(
                "residual_query_model_option requires recurrent_flag=True, "
                "AttentionResidualConfig and recurrent_residual_model_flag=True."
            )
        if self.residual_query_model_option is ProjectionModelOptions.RECURRENT_LINEAR:
            raise ValueError(
                "residual_query_model_option does not support RECURRENT_LINEAR."
            )

    def configure_query(self, residual: ResidualConfig | None) -> ResidualConfig | None:
        if not isinstance(residual, AttentionResidualConfig):
            return residual
        query = self.residual_query_model_config
        if query is None:
            query = residual.model_config
        if self.residual_query_model_config is None and isinstance(
            query, LayerStackConfig
        ):
            query = self.__query_projection(query)
        return replace(
            residual,
            model_config=query,
            share_model_flag=self.recurrent_residual_share_model_flag,
        )

    def __query_projection(
        self, stack: LayerStackConfig
    ) -> LayerStackConfig | LinearLayerConfig:
        option = self.residual_query_model_option
        if option is None or option is ProjectionModelOptions.LINEAR_STACK:
            return stack
        layer = stack.layer_config
        if layer is None or not isinstance(layer.layer_model_config, LinearLayerConfig):
            raise TypeError(
                "The residual query stack requires a linear layer template."
            )
        linear = layer.layer_model_config
        if option is ProjectionModelOptions.LINEAR:
            return linear
        adaptive = self.residual_query_adaptive_options
        if adaptive is None:
            raise ValueError("ADAPTIVE_LINEAR requires adaptive query options.")
        projection = adaptive.projection(bias_flag=linear.bias_flag)
        return replace(
            stack, layer_config=replace(layer, layer_model_config=projection)
        )


def query_overrides(values: dict[str, Any], source: ModuleType) -> dict[str, Any]:
    """Resolve the query separately from the encoder's adaptive parameters."""
    result: dict[str, Any] = {}
    for key in ("recurrent_residual_model_flag", "recurrent_residual_share_model_flag"):
        default = getattr(source, key.upper())
        if key in values or default:
            result[key] = values.get(key, default)
    projection = values.get(
        "residual_query_model_option", source.RESIDUAL_QUERY_MODEL_OPTION
    )
    template = values.get(
        "residual_query_model_config", source.RESIDUAL_QUERY_MODEL_CONFIG
    )
    if template is not None:
        result["residual_query_model_config"] = template
    if projection is not None:
        result["residual_query_model_option"] = projection
    if projection is ProjectionModelOptions.ADAPTIVE_LINEAR:
        result["residual_query_adaptive_options"] = adaptive_options(
            "residual_query_", values, source
        )
    elif values.get(
        "residual_query_adaptive_generator_stack_weighted_residual_flag",
        source.RESIDUAL_QUERY_ADAPTIVE_GENERATOR_STACK_WEIGHTED_RESIDUAL_FLAG,
    ):
        raise ValueError(
            "The weighted query scorer requires residual_query_model_option=ADAPTIVE_LINEAR."
        )
    else:
        supplied = pop_role_adaptive("residual_query_", dict(values), source)
        for key, value in supplied.items():
            if value is not None and value is not False:
                raise ValueError(
                    f"{key} requires residual_query_model_option=ADAPTIVE_LINEAR."
                )
    return result


@dataclass(frozen=True, kw_only=True)
class VitSequenceResidualOptions(SequenceResidualOptions):
    """ViT encoders that attach the residual when selecting the recurrent variant."""

    query: QueryOptions = QueryOptions()
    query_stack: ResidualStackSettings | None = None

    def configure_stack(self, stack: _Block) -> _Block | RecurrentCompositionConfig:
        self.query.validate_query(
            isinstance(stack, RecurrentLayerConfig),
            self.recurrent_residual_connection_option,
        )
        return super().configure_stack(stack)

    def _build_residual_config(self) -> ResidualConfig | None:
        if not self.query.recurrent_residual_model_flag:
            return super()._build_residual_config()
        residual = build_residual_config(
            self.recurrent_residual_connection_option,
            True,
            self.query_stack,
            residual_block_size=self.recurrent_residual_block_size,
            residual_rms_norm_epsilon=self.recurrent_residual_rms_norm_epsilon,
        )
        return self.query.configure_query(residual)


def resolve_encoder_options(
    values: dict[str, Any],
    source: ModuleType,
    build_options: Callable[[dict[str, Any], ModuleType], dict[str, Any]],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Bind the sequence query without forwarding its options to nested layers."""
    query = QueryOptions(**query_overrides(values, source))
    encoder = {
        key: value
        for key, value in values.items()
        if not key.startswith("residual_query_")
        and key
        not in {"recurrent_residual_model_flag", "recurrent_residual_share_model_flag"}
    }
    if source.RECURRENT_FLAG:
        encoder.setdefault("recurrent_flag", True)
    if query.recurrent_residual_model_flag:
        encoder.setdefault(
            "residual_stack_independent_flag", source.RESIDUAL_STACK_INDEPENDENT_FLAG
        )
    settings = build_options(encoder, source)
    updates: dict[str, Any] = {"query": query}
    if query.recurrent_residual_model_flag:
        submodule = settings["submodule_stack_options"]
        updates["query_stack"] = submodule.residual_stack_options
    return settings, updates
