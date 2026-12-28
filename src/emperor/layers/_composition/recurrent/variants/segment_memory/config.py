from dataclasses import dataclass

from emperor._validation import ConfigurationVisit
from emperor.config import optional_field
from emperor.layers._composition.recurrent.config import (
    RecurrentDefaults,
    RecurrentLayerConfig,
)


@dataclass
class SegmentMemoryRecurrentConfig(RecurrentLayerConfig):
    segment_length: int | None = optional_field(
        "Positive number of public tokens per segment, excluding memory."
    )
    memory_slots: int | None = optional_field(
        "Positive number of memory tokens prepended and appended to every segment."
    )
    max_segments: int | None = optional_field(
        "Maximum shared processor invocations per full sequence scan."
    )
    max_segment_tokens: int | None = optional_field(
        "Maximum augmented segment length, including both banks of memory slots."
    )
    detach_memory_flag: bool | None = optional_field(
        "Stop gradients through write slots before the next segment."
    )
    pointwise_mixing_flag: bool | None = optional_field(
        "Add a masked mean to each augmented input, using prefix means for causal "
        "models. Defaults to enabled for pointwise stacks and disabled for "
        "native sequence processors."
    )

    DEFAULTS = RecurrentDefaults(
        segment_length=2,
        memory_slots=1,
        max_segments=512,
        max_segment_tokens=4096,
        detach_memory_flag=False,
    )

    def native_sequence_block(self) -> bool:
        block = self.block_config
        if block is None:
            return False
        if getattr(block.registry_owner(), "requires_sequence_input", False):
            return True
        return any(
            hasattr(visit.config, "batch_first_flag")
            or hasattr(visit.config, "slots_per_expert")
            for visit in ConfigurationVisit.walk(block, "block_config")
        )

    def _registry_owner(self) -> type:
        from emperor.layers._composition.recurrent.variants.segment_memory.core import (
            SegmentMemoryRecurrent,
        )

        return SegmentMemoryRecurrent
