from __future__ import annotations

from typing import TYPE_CHECKING, Final, Protocol

if TYPE_CHECKING:
    from emperor.config import ConfigBase, ModelConfig
    from models._recurrent_compression import RecurrentCompressionOptions


class _SequenceSettings(Protocol):
    @property
    def runtime(self) -> RecurrentCompressionOptions: ...

    learning_rate: Final[float | None]
    batch_size: Final[int | None]
    input_dim: Final[int | None]
    hidden_dim: Final[int | None]
    output_dim: Final[int | None]
    sequence_length: Final[int | None]


def sequence_model_config(
    settings: _SequenceSettings,
    experiment_config: ConfigBase,
    *,
    image_height: int | None = None,
) -> ModelConfig:
    from dataclasses import replace

    from emperor.config import ModelConfig
    from models._recurrent_compression import configure_sequence_stacks

    compression = settings.runtime.recurrent_compression_config
    experiment_config = configure_sequence_stacks(
        experiment_config,
        compression,
        settings.sequence_length,
        image_height=image_height,
    )
    supervision = getattr(settings.runtime, "supervision", None)
    if supervision is not None:
        experiment_config = replace(experiment_config, supervision=supervision)
    return ModelConfig(
        learning_rate=settings.learning_rate,
        batch_size=settings.batch_size,
        input_dim=settings.input_dim,
        hidden_dim=settings.hidden_dim,
        output_dim=settings.output_dim,
        sequence_length=settings.sequence_length,
        experiment_config=experiment_config,
    )
