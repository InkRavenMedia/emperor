from emperor.datasets.rl._base import GymEnvironment


class CartPole(GymEnvironment):
    env_id: str = "CartPole-v1"
    observation_dim: int = 4
    num_actions: int = 2
    num_classes: int = num_actions
    flattened_input_dim: int = observation_dim
