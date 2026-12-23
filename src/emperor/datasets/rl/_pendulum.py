import torch

from emperor.datasets.rl._base import GymEnvironment


class Pendulum(GymEnvironment):
    env_id: str = "Pendulum-v1"
    observation_dim: int = 3
    num_actions: int = 0
    num_classes: int = 0
    flattened_input_dim: int = observation_dim
    _action_dtype = torch.float32
