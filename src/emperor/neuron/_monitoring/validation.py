from emperor.monitoring import MonitorSettings


class NeuronMonitorValidator(MonitorSettings.VALIDATOR):
    @staticmethod
    def validate_cluster_ownership(
        beam_width: int, owner: object, callback: object
    ) -> None:
        if beam_width == 1 and owner is not None and owner is not callback:
            raise RuntimeError(
                "NeuronCluster is already monitored by another "
                "NeuronClusterMonitorCallback."
            )
