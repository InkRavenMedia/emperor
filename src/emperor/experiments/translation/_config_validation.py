import math

from emperor.experiments._validation import ClusterExperimentValidator


class TranslationConfigValidator(ClusterExperimentValidator):
    @staticmethod
    def validate_positive_integer(value: object, field_name: str) -> None:
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(
                f"Translation config.{field_name} must be a positive integer."
            )

    @staticmethod
    def validate_integer(value: object, field_name: str) -> None:
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"Translation config.{field_name} must be an integer.")

    @staticmethod
    def validate_label_smoothing(value: object) -> None:
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or not 0 <= value <= 1
        ):
            raise ValueError(
                "Translation config.label_smoothing must be a finite real number "
                "between 0 and 1 inclusive."
            )

    @staticmethod
    def validate_generation_metrics_flag(value: object) -> None:
        if not isinstance(value, bool):
            raise ValueError(
                "Translation config.generation_metrics_flag must be a boolean."
            )
