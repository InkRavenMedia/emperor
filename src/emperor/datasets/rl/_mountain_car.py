from emperor.datasets.rl._base import GymEnvironment


class MountainCar(GymEnvironment):
    env_id: str = "MountainCar-v0"
    observation_dim: int = 2
    num_actions: int = 3
    num_classes: int = num_actions
    flattened_input_dim: int = observation_dim
