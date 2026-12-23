from emperor.datasets.rl._base import GymEnvironment


class LunarLander(GymEnvironment):
    env_id: str = "LunarLander-v3"
    observation_dim: int = 8
    num_actions: int = 4
    num_classes: int = num_actions
    flattened_input_dim: int = observation_dim
