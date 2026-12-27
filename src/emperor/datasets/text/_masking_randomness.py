from typing import Self, cast

import torch

from emperor.datasets.text._masking_validation import MaskingRandomnessValidator


class SplitRandomness:
    def __init__(self, seed: int) -> None:
        self.seed = seed
        self.loader = torch.Generator().manual_seed(seed)
        self.masking = torch.Generator().manual_seed(seed)


class MaskingRandomness:
    VALIDATOR = MaskingRandomnessValidator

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
        cls.VALIDATOR.validate_checkpoint_seed(seed)
        restored = cls(cast(int, seed))
        for name, split in restored._splits():
            for kind, stream in (("loader", split.loader), ("masking", split.masking)):
                value = state[f"{name}_{kind}"]
                cls.VALIDATOR.validate_stream_state(name, kind, value)
                expected_seed = stream.initial_seed()
                stream.set_state(cast(torch.Tensor, value).cpu())
                cls.VALIDATOR.validate_stream_seed(
                    name, kind, stream.initial_seed(), expected_seed
                )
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
