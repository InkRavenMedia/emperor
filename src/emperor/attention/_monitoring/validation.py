from emperor.monitoring import MonitorSettings


class AttentionMonitorValidator(MonitorSettings.VALIDATOR):
    @staticmethod
    def validate_observable_method(owner: object, method_name: str) -> None:
        original_method = getattr(owner, method_name, None)
        if not callable(original_method):
            raise AttributeError(
                f"{type(owner).__name__}.{method_name} must be callable for "
                "attention monitoring."
            )
