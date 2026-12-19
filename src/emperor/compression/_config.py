from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Self

from emperor.compression._options import (
    CompressionAxisOptions,
    CompressionOptions,
    RestorationOptions,
)
from emperor.config import ConfigBase, optional_field
from emperor.linears import LinearLayerConfig

if TYPE_CHECKING:
    from emperor.compression._base import Compression


@dataclass(kw_only=True)
class CompressionConfig(ConfigBase):
    input_dim: int | None = optional_field(
        "Feature width before compression, supplied by the enclosing model."
    )
    max_slots: int | None = optional_field(
        "Compressed width or token count. SOFT_SLOT caps sequence slots at the valid length."
    )
    scorer_config: LinearLayerConfig | None = optional_field(
        "SOFT_SLOT linear or adaptive scorer. Scores each input token, or each "
        "scalar for FEATURE. Defaults to an inherited template or a biased linear."
    )
    option: CompressionOptions | None = optional_field(
        "Compression method. Defaults to SOFT_SLOT when enabled."
    )
    axis: CompressionAxisOptions | None = optional_field(
        "SEQUENCE shortens the token axis (default). FEATURE shortens the last axis per row."
    )
    sequence_length: int | None = optional_field(
        "Exact input length for sequence TOKEN_MIXER or PRESERVE_AND_APPEND."
    )
    compression_model_config: ConfigBase | None = optional_field(
        "TOKEN_MIXER model mapping the original axis to max_slots. Defaults to a linear."
    )
    decompression_model_config: ConfigBase | None = optional_field(
        "Independent TOKEN_MIXER model restoring the original axis. Defaults to a linear."
    )
    share_parameters_flag: bool | None = optional_field(
        "Share adaptive parameters across channels within each image for "
        "token-axis projections, including suffix generation. Defaults to False."
    )
    restoration_option: RestorationOptions | None = optional_field(
        "DECOMPRESS restores all positions (default). PRESERVE_AND_APPEND keeps "
        "the processed slots and generates only the remaining latent positions."
    )
    generator_model_config: ConfigBase | None = optional_field(
        "Token-axis generator from max_slots to sequence_length minus max_slots. "
        "Used only with PRESERVE_AND_APPEND."
    )
    generator_gate_flag: bool | None = optional_field(
        "Scale only appended vectors by a learned scalar initialized to 0.01. "
        "Disabled by default."
    )

    @property
    def requires_fixed_sequence(self) -> bool:
        return self.axis is not CompressionAxisOptions.FEATURE and (
            self.option is CompressionOptions.TOKEN_MIXER
            or self.restoration_option is RestorationOptions.PRESERVE_AND_APPEND
        )

    def _registry_owner(self) -> type[Compression]:
        if self.option is None or self.option is CompressionOptions.SOFT_SLOT:
            from emperor.compression._variants.soft_slot import SoftSlotCompression

            return SoftSlotCompression
        if self.option is CompressionOptions.TOKEN_MIXER:
            from emperor.compression._variants.token_mixer import TokenMixerCompression

            return TokenMixerCompression
        raise TypeError("Compression option must be a CompressionOptions member.")

    def build(self, overrides: ConfigBase | None = None) -> Compression:
        if overrides is not None and not isinstance(overrides, CompressionConfig):
            raise TypeError("Compression overrides must be a CompressionConfig.")
        selection = self
        if overrides is not None and overrides.option is not None:
            selection = replace(self, option=overrides.option)
        return selection.registry_owner()(self, overrides)

    def with_scorer_template(
        self, template: LinearLayerConfig | None, input_dim: int | None
    ) -> Self:
        if (
            self.option is CompressionOptions.TOKEN_MIXER
            or self.scorer_config is not None
            or template is None
        ):
            return self
        scorer = replace(
            deepcopy(template),
            input_dim=1 if self.axis is CompressionAxisOptions.FEATURE else input_dim,
            output_dim=self.max_slots,
            bias_flag=True if template.bias_flag is None else template.bias_flag,
        )
        return replace(self, scorer_config=scorer)
