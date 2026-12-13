from dataclasses import dataclass

from torch import Tensor

from emperor.experiments._perplexity import Perplexity

_PERPLEXITY = Perplexity()

TranslationBatch = tuple[Tensor, Tensor]


@dataclass(frozen=True)
class TranslationStepOutput:
    total_loss: Tensor
    nll: Tensor
    logits: Tensor
    labels: Tensor
    auxiliary_loss: Tensor

    def metrics(
        self,
        stage: str,
        pad_token_id: int,
    ) -> dict[str, Tensor]:
        valid_tokens = self.labels != pad_token_id
        predictions = self.logits.argmax(dim=-1)
        if bool(valid_tokens.any().item()):
            token_accuracy = (
                (predictions[valid_tokens] == self.labels[valid_tokens]).float().mean()
            )
        else:
            token_accuracy = self.logits.new_zeros(())
        perplexity = _PERPLEXITY.from_token_loss(self.nll)
        return {
            f"{stage}/loss": self.total_loss,
            f"{stage}/nll": self.nll,
            f"{stage}/perplexity": perplexity,
            f"{stage}/token_accuracy": token_accuracy,
            f"{stage}/auxiliary_loss": self.auxiliary_loss,
        }
