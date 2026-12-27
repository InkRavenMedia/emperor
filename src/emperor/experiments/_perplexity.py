import torch
from torch import Tensor

from emperor.experiments._validation import ExperimentLossValidator


class Perplexity:
    VALIDATOR = ExperimentLossValidator

    __MAXIMUM_TOKEN_LOSS = 20.0

    def from_token_loss(self, token_loss: Tensor) -> Tensor:
        self.VALIDATOR.validate_perplexity_token_loss(token_loss)
        detached_loss = token_loss.detach().reshape(())
        if detached_loss.dtype in (torch.float16, torch.bfloat16):
            detached_loss = detached_loss.float()
        bounded_loss = detached_loss.clamp(max=self.__MAXIMUM_TOKEN_LOSS)
        return bounded_loss.exp()
