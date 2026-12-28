from dataclasses import dataclass

from emperor._validation import ConfigurationVisit
from emperor.config import optional_field
from emperor.layers._composition.recurrent.config import (
    RecurrentDefaults,
    RecurrentLayerConfig,
)


@dataclass
class AppendOnlyThoughtRecurrentConfig(RecurrentLayerConfig):
    initialization_standard_deviation: float | None = optional_field(
        "Initial spread of the learned begin and end markers."
    )
    constant_pause_flag: bool | None = optional_field(
        "Compare against fixed zero pauses with the same positions and number of passes."
    )
    pointwise_mixing_flag: bool | None = optional_field(
        "Add a causal prefix mean to each private input. Defaults to enabled for independent rows."
    )
    use_package_embedding_flag: bool | None = optional_field(
        "Require the caller to encode private embeddings with its position and normalization rules. Enabled by GPT."
    )
    max_prefix_tokens: int | None = optional_field(
        "Maximum length of a prefix including both marker positions and all thoughts."
    )
    max_prefix_calls: int | None = optional_field(
        "Limit the number of prefix evaluations, including the final end-marker pass."
    )
    max_thought_elements: int | None = optional_field(
        "Maximum scalar elements in one bank of private per-position thoughts."
    )

    DEFAULTS = RecurrentDefaults(
        initialization_standard_deviation=0.02,
        constant_pause_flag=False,
        max_prefix_tokens=4096,
        max_prefix_calls=16384,
        max_thought_elements=67_108_864,
    )

    def native_sequence_block(self) -> bool:
        block = self.block_config
        if block is None:
            return False
        return bool(
            getattr(block.registry_owner(), "requires_sequence_input", False)
            or any(
                hasattr(visit.config, "batch_first_flag")
                or hasattr(visit.config, "slots_per_expert")
                for visit in ConfigurationVisit.walk(block, "block_config")
            )
        )

    def _registry_owner(self) -> type:
        from emperor.layers._composition.recurrent.variants.append_only_thought.core import (
            AppendOnlyThoughtRecurrent,
        )

        return AppendOnlyThoughtRecurrent
