from collections.abc import Iterable
from importlib import import_module
from typing import TYPE_CHECKING, Protocol, SupportsIndex

import numpy as np
import torch
from gymnasium import Env
from numpy.typing import NDArray
from torch.utils.data import DataLoader, Dataset

from emperor.datasets._base import DataModule
from emperor.datasets._loading import standard_loader

Observation = SupportsIndex | NDArray[np.float32]
_Action = SupportsIndex | NDArray[np.float32]
_Environment = Env[Observation, _Action]
_Transition = tuple[
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor
]


if TYPE_CHECKING:

    class _EnvironmentFactory(Protocol):
        def __call__(self, environment_id: str, /, **options: bool) -> _Environment: ...


class _TransitionDataset(Dataset[_Transition]):
    """Dataset of (state, action, reward, next_state, done) transitions."""

    def __init__(
        self,
        states: torch.Tensor,
        actions: torch.Tensor,
        rewards: torch.Tensor,
        next_states: torch.Tensor,
        dones: torch.Tensor,
    ) -> None:
        self.states = states
        self.actions = actions
        self.rewards = rewards
        self.next_states = next_states
        self.dones = dones

    def __len__(self) -> int:
        return len(self.states)

    def __getitem__(self, index: int) -> _Transition:
        return (
            self.states[index],
            self.actions[index],
            self.rewards[index],
            self.next_states[index],
            self.dones[index],
        )


class GymEnvironment(DataModule):
    """Base class for Gymnasium environments wrapped as a DataModule.

    Each item in the dataset is a transition tuple:
        (state, action, reward, next_state, done)

    The environment is also exposed as `self.env` for online interaction
    during training (e.g. for DQN or policy gradient loops).
    """

    env_id: str = ""
    observation_dim: int = 0
    num_actions: int = 0
    num_classes: int = 0  # = num_actions for discrete, 0 for continuous
    flattened_input_dim: int = 0  # = observation_dim
    _action_dtype: torch.dtype = torch.long

    def __init__(
        self,
        batch_size: int = 64,
        num_episodes: int = 500,
        seed: int | None = None,
    ) -> None:
        super().__init__()
        self.batch_size = batch_size
        self.num_episodes = num_episodes
        self.seed = None if seed is None else int(seed)
        self.env: _Environment | None = None

    def prepare_data(self) -> None:
        """Gymnasium creates environments during setup."""

    def _setup_fit(self) -> None:
        self._replace_environment()
        try:
            train = self._collect_transitions(
                self.num_episodes,
                seed=self._seed_for_stage("fit"),
            )
            val = self._collect_transitions(
                self._validation_episode_count(),
                seed=self._seed_for_stage("validate"),
            )
        except BaseException:
            self.close()
            raise
        self.train = train
        self.val = val

    def _setup_validate(self) -> None:
        self._replace_environment()
        try:
            val = self._collect_transitions(
                self._validation_episode_count(),
                seed=self._seed_for_stage("validate"),
            )
        except BaseException:
            self.close()
            raise
        self.val = val

    def _make_env(self) -> _Environment:
        make_environment: _EnvironmentFactory = import_module("gymnasium").make
        return make_environment(self.env_id, **self._environment_options())

    def _environment_options(self) -> dict[str, bool]:
        return {}

    def _replace_environment(self) -> None:
        self.close()
        self.env = self._make_env()

    def _validation_episode_count(self) -> int:
        return max(1, self.num_episodes // 5)

    def _seed_for_stage(self, stage: str) -> int | None:
        if self.seed is None:
            return None
        return self.seed if stage == "fit" else self.seed + 1

    def _collect_transitions(
        self,
        num_episodes: int,
        *,
        seed: int | None,
    ) -> _TransitionDataset:
        environment = self.env
        if environment is None:
            raise RuntimeError("Gym environment must be created before collection.")
        states: list[Observation | list[float]] = []
        actions: list[_Action] = []
        rewards: list[float] = []
        next_states: list[Observation | list[float]] = []
        dones: list[float] = []
        if seed is not None:
            environment.action_space.seed(seed)
        for episode_index in range(num_episodes):
            if episode_index == 0 and seed is not None:
                state, _ = environment.reset(seed=seed)
            else:
                state, _ = environment.reset()
            done = False
            while not done:
                action = environment.action_space.sample()
                next_state, reward, terminated, truncated, _ = environment.step(action)
                done = terminated or truncated
                states.append(self._encode_state(state))
                actions.append(action)
                rewards.append(float(reward))
                next_states.append(self._encode_state(next_state))
                dones.append(float(done))
                state = next_state
        return _TransitionDataset(
            torch.tensor(np.array(states), dtype=torch.float32),
            torch.tensor(np.array(actions), dtype=self._action_dtype),
            torch.tensor(np.array(rewards), dtype=torch.float32),
            torch.tensor(np.array(next_states), dtype=torch.float32),
            torch.tensor(np.array(dones), dtype=torch.float32),
        )

    def _encode_state(self, state: Observation) -> Observation | list[float]:
        return state

    def close(self) -> None:
        environment = self.env
        self.env = None
        if environment is not None:
            environment.close()

    def teardown(self, stage: str | None = None) -> None:
        del stage
        self.close()

    def get_dataloader(self, train: bool) -> DataLoader[_Transition]:
        return standard_loader(
            self.train if train else self.val,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            train=train,
        )

    def _text_labels(self, indices: Iterable[int | torch.Tensor]) -> list[str]:
        raise NotImplementedError("RL environments do not have text labels.")
