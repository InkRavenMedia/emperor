from torch import Tensor

from emperor.experiments._config_validation import ExperimentConfigValidator


class MaskedLanguageModelExperimentValidator(ExperimentConfigValidator):
    @staticmethod
    def validate_batch_width(width: int) -> None:
        if width not in (2, 3, 4):
            raise ValueError(
                "MaskedLanguageModelExperiment batches must contain "
                "(input_ids, labels), (input_ids, labels, attention_mask), "
                "or (input_ids, labels, attention_mask, token_type_ids)."
            )

    @staticmethod
    def validate_batch_geometry(
        input_ids: object,
        labels: object,
        attention_mask: object,
        token_type_ids: object,
    ) -> None:
        if (
            not isinstance(input_ids, Tensor)
            or not isinstance(labels, Tensor)
            or input_ids.ndim != 2
            or labels.ndim != 2
        ):
            raise ValueError(
                "Masked-language-model input IDs and labels must be rank-2 tensors."
            )
        if input_ids.shape != labels.shape:
            raise ValueError(
                "Masked-language-model input IDs and labels must have equal shapes."
            )
        if attention_mask is not None and (
            not isinstance(attention_mask, Tensor)
            or attention_mask.ndim != 2
            or attention_mask.shape != input_ids.shape
        ):
            raise ValueError(
                "Masked-language-model attention mask must be a rank-2 tensor "
                "matching the input shape."
            )
        if token_type_ids is not None and (
            not isinstance(token_type_ids, Tensor)
            or token_type_ids.ndim != 2
            or token_type_ids.shape != input_ids.shape
        ):
            raise ValueError(
                "Masked-language-model token-type IDs must be a rank-2 tensor "
                "matching the input shape."
            )

    @staticmethod
    def validate_output_pair(output: tuple[object, ...]) -> None:
        if len(output) != 2:
            raise ValueError(
                "Masked-language-model tuple outputs must be a two-item tuple "
                "containing (logits, auxiliary_loss)."
            )

    @staticmethod
    def validate_logits(logits: object, labels: Tensor, vocab_size: int) -> None:
        if not isinstance(logits, Tensor) or logits.ndim != 3:
            raise ValueError(
                "Masked-language-model MLM logits must be a rank-3 tensor with "
                "shape [batch, sequence, vocabulary]."
            )
        if logits.shape[:2] != labels.shape:
            raise ValueError(
                "Masked-language-model logits and labels must share batch and "
                "sequence dimensions."
            )
        if logits.size(-1) != vocab_size:
            raise ValueError(
                "Masked-language-model logits vocabulary dimension must equal "
                f"config.output_dim ({vocab_size}), received "
                f"{logits.size(-1)}."
            )
