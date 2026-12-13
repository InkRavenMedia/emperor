"""Per-split random streams for token masking and worker initialization."""

from typing import Self

import torch


class SplitRandomness:
    """Keep the sampler and zero-worker mask draws independent."""

    def __init__(self, seed: int) -> None:
        self.seed = seed
        self.loader = torch.Generator().manual_seed(seed)
        self.masking = torch.Generator().manual_seed(seed)


class MaskingRandomness:
    """Persist streams across loader recreation and restore them in place."""

    def __init__(self, seed: int | None) -> None:
        if seed is None:
            seed = int(torch.empty((), dtype=torch.int64).random_())
        self.seed = seed
        self.train = SplitRandomness(seed)
        self.valid = SplitRandomness(seed + 1)
        self.test = SplitRandomness(seed + 2)

    def state_dict(self) -> dict[str, object]:
        state: dict[str, object] = {"seed": self.seed}
        for name, split in self._splits():
            state[f"{name}_loader"] = split.loader.get_state()
            state[f"{name}_masking"] = split.masking.get_state()
        return state

    @classmethod
    def from_state_dict(cls, state: dict[str, object]) -> Self:
        seed = state["seed"]
        if type(seed) is not int:
            raise ValueError("Masking checkpoint requires an integer seed.")
        # Validate all six states before altering a running loader.
        restored = cls(seed)
        for name, split in restored._splits():
            for kind, stream in (("loader", split.loader), ("masking", split.masking)):
                value = state[f"{name}_{kind}"]
                if not isinstance(value, torch.Tensor):
                    raise ValueError(f"Expected a tensor for {name} {kind} state.")
                expected_seed = stream.initial_seed()
                stream.set_state(value.cpu())
                if stream.initial_seed() != expected_seed:
                    raise ValueError(f"{name} {kind} state has a mismatched seed.")
        return restored

    def load_state_dict(self, state: dict[str, object]) -> None:
        restored = self.from_state_dict(state)
        self.seed = restored.seed
        for (_, current), (_, saved) in zip(
            self._splits(), restored._splits(), strict=True
        ):
            current.seed = saved.seed
            current.loader.set_state(saved.loader.get_state())
            current.masking.set_state(saved.masking.get_state())

    def _splits(self) -> tuple[tuple[str, SplitRandomness], ...]:
        return ("train", self.train), ("valid", self.valid), ("test", self.test)
