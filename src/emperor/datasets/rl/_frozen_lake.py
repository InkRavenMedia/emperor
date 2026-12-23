import numpy as np

from emperor.datasets.rl._base import GymEnvironment, Observation


class FrozenLake(GymEnvironment):
    env_id: str = "FrozenLake-v1"
    observation_dim: int = 16
    num_actions: int = 4
    num_classes: int = num_actions
    flattened_input_dim: int = observation_dim

    def __init__(
        self,
        batch_size: int = 64,
        num_episodes: int = 1000,
        is_slippery: bool = True,
        seed: int | None = None,
    ) -> None:
        super().__init__(
            batch_size=batch_size,
            num_episodes=num_episodes,
            seed=seed,
        )
        self.is_slippery = is_slippery

    def _environment_options(self) -> dict[str, bool]:
        return {"is_slippery": self.is_slippery}

    def _encode_state(self, state: Observation) -> list[float]:
        if isinstance(state, np.ndarray):
            raise TypeError("FrozenLake requires a discrete tile index.")
        encoded = [0.0] * self.observation_dim
        encoded[state] = 1.0
        return encoded
