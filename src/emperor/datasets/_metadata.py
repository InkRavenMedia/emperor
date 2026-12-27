from dataclasses import dataclass, replace

from emperor.datasets._validation import DatasetMetadataValidator


@dataclass(frozen=True)
class ResolvedDatasetMetadata:
    VALIDATOR = DatasetMetadataValidator

    vocab_size: int | None = None
    num_classes: int | None = None
    flattened_input_dim: int | None = None

    def resolve(
        self,
        *,
        vocab_size: int | None = None,
        num_classes: int | None = None,
        flattened_input_dim: int | None = None,
    ) -> "ResolvedDatasetMetadata":
        dimensions = {
            "vocab_size": vocab_size,
            "num_classes": num_classes,
            "flattened_input_dim": flattened_input_dim,
        }
        updates: dict[str, int] = {}
        for name, value in dimensions.items():
            if value is not None:
                self.VALIDATOR.validate_dimension(name, value)
                updates[name] = value
        return replace(self, **updates)
