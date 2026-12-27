import numpy as np

from emperor.datasets._validation import DataModuleValidator


class GymEnvironmentValidator(DataModuleValidator):
    @staticmethod
    def validate_environment_ready(environment: object) -> None:
        if environment is None:
            raise RuntimeError("Gym environment must be created before collection.")


class FrozenLakeValidator(GymEnvironmentValidator):
    @staticmethod
    def validate_tile_index(state: object) -> None:
        if isinstance(state, np.ndarray):
            raise TypeError("FrozenLake requires a discrete tile index.")
