from emperor.datasets.rl._base import GymEnvironment


class Acrobot(GymEnvironment):
    env_id: str = "Acrobot-v1"
    observation_dim: int = 6
    num_actions: int = 3
    num_classes: int = num_actions
    flattened_input_dim: int = observation_dim
