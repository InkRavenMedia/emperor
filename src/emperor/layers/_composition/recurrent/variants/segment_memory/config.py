from dataclasses import dataclass, field

from emperor._validation import ConfigurationVisit
from emperor.config import optional_field
from emperor.layers._composition.recurrent.config import RecurrentLayerConfig


@dataclass
class SegmentMemoryRecurrentConfig(RecurrentLayerConfig):
    """Scan a sequence with shared read and write memory at segment boundaries."""

    segment_length: int = field(
        default=2,
        metadata={
            "help": "Positive number of public tokens per segment, excluding memory."
        },
    )
    memory_slots: int = field(
        default=1,
        metadata={
            "help": "Positive number of memory tokens prepended and appended to every segment."
        },
    )
    max_segments: int = field(
        default=512,
        metadata={
            "help": "Maximum shared processor invocations per full sequence scan."
        },
    )
    max_segment_tokens: int = field(
        default=4096,
        metadata={
            "help": "Maximum augmented segment length, including both banks of memory slots."
        },
    )
    detach_memory_flag: bool = field(
        default=False,
        metadata={
            "help": "Stop gradients through write slots before the next segment."
        },
    )
    pointwise_mixing_flag: bool | None = optional_field(
        "Add a masked mean to each augmented input, using prefix means for causal "
        "models. Defaults to enabled for pointwise stacks and disabled for "
        "native sequence processors."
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
