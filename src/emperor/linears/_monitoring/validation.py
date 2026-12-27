from emperor.monitoring import MonitorSettings


class LinearMonitorValidator(MonitorSettings.VALIDATOR):
    @classmethod
    def validate_log_interval(cls, value: object) -> None:
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError("log_every_n_steps must be an int.")
        cls.validate_positive_interval("log_every_n_steps", value)

    @staticmethod
    def validate_weight_conditioning(value: object) -> None:
        if not isinstance(value, bool):
            raise TypeError("log_weight_conditioning must be a bool.")
