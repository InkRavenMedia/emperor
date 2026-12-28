from dataclasses import replace
from typing import Final, Protocol, cast

import torch
from torch import Tensor, nn

from emperor.config import ConfigBase, ModelConfig
from emperor.experiments.classifier import ClassifierExperiment
from emperor.experts import MixtureOfExpertsModelConfig, SoftMixtureOfExpertsConfig
from emperor.halting import TaskReadout
from emperor.layers import (
    LatentProgramLayerState,
    LatentProgramRecurrentConfig,
    Layer,
    LayerState,
    RecurrentCompositionConfig,
)
from emperor.nn import Module


class ClassifierStages(Protocol):
    input_model_config: Final[ConfigBase | None]
    model_config: Final[ConfigBase | None]
    output_model_config: Final[ConfigBase | None]


class _DimensionOverrides(Protocol):
    def __call__(
        self, *, input_dim: int | None, output_dim: int | None
    ) -> ConfigBase: ...


def build_stage(
    stage: ConfigBase, *, input_dim: int | None, output_dim: int | None
) -> Module:
    if isinstance(stage, RecurrentCompositionConfig):
        # A fresh subclass instance would reset method-specific defaults while
        # binding the two dimensions. Preserve every caller-selected option.
        return replace(
            stage,
            input_dim=stage.input_dim if input_dim is None else input_dim,
            output_dim=stage.output_dim if output_dim is None else output_dim,
        ).build()
    overrides_type = cast(_DimensionOverrides, type(stage))
    overrides = overrides_type(input_dim=input_dim, output_dim=output_dim)
    return stage.build(overrides=overrides)


def uses_soft_experts(model: ConfigBase) -> bool:
    if isinstance(model, RecurrentCompositionConfig):
        return any(uses_soft_experts(block) for block in model.transition_configs())
    if not isinstance(model, MixtureOfExpertsModelConfig):
        return False
    stack = model.stack_config
    if stack is None or stack.layer_config is None:
        return False
    return isinstance(stack.layer_config.layer_model_config, SoftMixtureOfExpertsConfig)


class ThreeStageFeatures(nn.Module):
    def build_backbone(self, config: ModelConfig) -> None:
        stages = cast(ClassifierStages | None, config.experiment_config)
        if stages is None:
            raise ValueError("experiment_config is required to build the model")
        if stages.input_model_config is None:
            raise ValueError("experiment_config.input_model_config is required")
        if stages.model_config is None:
            raise ValueError("experiment_config.model_config is required")
        self.experiment_config = stages
        self.input_model = build_stage(
            stages.input_model_config,
            input_dim=config.input_dim,
            output_dim=config.hidden_dim,
        )
        main = stages.model_config
        self.program: LatentProgramRecurrentConfig | None = None
        if isinstance(main, LatentProgramRecurrentConfig):
            if config.output_dim is None or main.num_classes not in (
                None,
                config.output_dim,
            ):
                raise ValueError("num_classes must match the classifier output_dim.")
            main = replace(
                main,
                num_classes=config.output_dim,
                input_dim=config.hidden_dim,
                output_dim=config.hidden_dim,
            )
            self.program = main
        self.single_token_sequence = uses_soft_experts(main)
        self.main_model = build_stage(
            main,
            input_dim=config.hidden_dim,
            output_dim=config.hidden_dim,
        )

    def forward(self, X: Tensor) -> LayerState:
        inputs = torch.flatten(X, start_dim=1)
        input_state = Layer.run_model_from_hidden(self.input_model, inputs)
        features = (
            input_state.hidden.unsqueeze(1)
            if self.single_token_sequence
            else input_state.hidden
        )
        main_state = Layer.run_model_from_hidden(self.main_model, features)
        return LayerState(
            hidden=main_state.hidden.squeeze(1)
            if self.single_token_sequence
            else main_state.hidden,
            loss=LayerState.sum_losses(input_state.loss, main_state.loss),
        )


class ThreeStageClassifier(ThreeStageFeatures, ClassifierExperiment):
    masked_backbone_type = ThreeStageFeatures

    def __init__(self, config: ModelConfig):
        super().__init__(config)
        self.build_backbone(config)
        if self.experiment_config.output_model_config is None:
            raise ValueError("experiment_config.output_model_config is required")
        self.output_model = build_stage(
            self.experiment_config.output_model_config,
            input_dim=config.hidden_dim,
            output_dim=config.output_dim,
        )

    def _predict(self, hidden: Tensor, padding: Tensor | None) -> Tensor:
        if self.single_token_sequence and hidden.ndim == 3:
            hidden = hidden.squeeze(1)
        return Layer.run_model_from_hidden(self.output_model, hidden).hidden

    def forward(self, X: Tensor) -> Tensor | tuple[Tensor, Tensor]:
        if self.program is not None:
            raise ValueError(
                "Latent program search requires support pairs. Use forward_episode."
            )
        with TaskReadout.bind(self._predict, modules=(self.output_model,)):
            features = super().forward(X.to(self.device))
        return self._classify(features)

    def _classify(self, features: LayerState) -> Tensor | tuple[Tensor, Tensor]:
        output_state = Layer.run_model_from_hidden(self.output_model, features.hidden)
        loss = LayerState.sum_losses(features.loss, output_state.loss)
        if loss is None:
            return output_state.hidden
        return output_state.hidden, loss

    def _score_support(self, hidden: Tensor, padding: Tensor | None) -> Tensor:
        result = Layer.run_model_from_hidden(self.output_model, hidden)
        if result.loss is not None:
            raise ValueError(
                "The support readout must return logits without an auxiliary loss."
            )
        return result.hidden

    def forward_episode(
        self,
        X: Tensor,
        support_inputs: Tensor,
        support_outputs: Tensor,
        support_mask: Tensor | None = None,
    ) -> Tensor | tuple[Tensor, Tensor]:
        """Classify one query per row from that row's valid demonstrations."""
        program = self.program
        if program is None or program.output_dim is None or program.num_classes is None:
            raise ValueError("forward_episode requires LatentProgramRecurrentConfig.")
        if any(module.training for module in self.modules()):
            raise ValueError("Use eval() for support-set search with fixed weights.")
        if (
            X.ndim < 2
            or X.numel() == 0
            or not X.is_floating_point()
            or support_inputs.ndim != X.ndim + 1
            or support_inputs.size(0) != X.size(0)
            or support_inputs.shape[2:] != X.shape[1:]
            or support_inputs.dtype != X.dtype
        ):
            raise ValueError(
                "support_inputs must match the floating query batch and features in [B,S,...] order."
            )
        batch, size = support_inputs.shape[:2]
        if not 1 <= size <= program.max_support_pairs:
            raise ValueError(
                "The episode must have between one and max_support_pairs demonstrations."
            )
        if (
            max(
                support_inputs.numel(),
                batch * size * (program.output_dim + program.num_classes),
            )
            > program.max_episode_elements
        ):
            raise ValueError("The episode exceeds max_episode_elements.")
        if support_outputs.dtype != torch.long or support_outputs.shape != (
            batch,
            size,
        ):
            raise ValueError("support_outputs must contain int64 class labels [B,S].")
        if support_mask is None:
            support_mask = torch.ones(batch, size, dtype=torch.bool, device=self.device)
        if (
            support_mask.shape != (batch, size)
            or support_mask.dtype != torch.bool
            or not support_mask.any(1).all()
        ):
            raise ValueError(
                "support_mask must be boolean [B,S] with a valid pair in each row."
            )
        mask = support_mask.to(self.device)
        valid = mask.flatten().nonzero(as_tuple=True)[0]
        # Padding must never enter an adaptive generator, including in backward.
        rows = (
            support_inputs.to(self.device)
            .reshape(batch * size, -1)
            .index_select(0, valid)
        )
        support = Layer.run_model_from_hidden(self.input_model, rows)
        if support.loss is not None:
            raise ValueError(
                "The support encoder must return features without an auxiliary loss."
            )
        encoded = support.hidden.new_zeros(batch * size, program.output_dim).index_copy(
            0, valid, support.hidden
        )
        query = Layer.run_model_from_hidden(
            self.input_model, X.to(self.device).flatten(1)
        )
        episode = LatentProgramLayerState(
            hidden=query.hidden,
            loss=query.loss,
            support_inputs=encoded.reshape(batch, size, -1),
            support_outputs=support_outputs.to(self.device),
            support_mask=mask,
        )
        with TaskReadout.bind(self._score_support, modules=(self.output_model,)):
            features = self.main_model(episode)
        return self._classify(features)
