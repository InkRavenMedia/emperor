from collections.abc import Container


class MonitorValidator:
    @staticmethod
    def validate_observer_registration(name: str, methods: Container[str]) -> None:
        if name in methods:
            raise ValueError(f"{name} already has an observer in this registration.")

    @staticmethod
    def validate_history_settings(max_entries: int, normalization: str) -> None:
        if max_entries <= 0:
            raise ValueError("max_entries must be greater than 0.")
        if normalization not in ("maximum", "unit_interval"):
            raise ValueError(
                "normalization must be either 'maximum' or 'unit_interval'."
            )

    @staticmethod
    def validate_log_cadence(log_every_n_steps: int) -> None:
        if log_every_n_steps < 1:
            raise ValueError("monitor log cadence must be at least one step.")

    @staticmethod
    def validate_positive_interval(option_name: str, value: int) -> None:
        if value <= 0:
            raise ValueError(f"{option_name} must be greater than 0.")

    @classmethod
    def validate_positive_integer(cls, option_name: str, value: object) -> None:
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(
                f"{option_name} must be a positive integer, "
                f"received {type(value).__name__}."
            )
        cls.validate_positive_interval(option_name, value)
