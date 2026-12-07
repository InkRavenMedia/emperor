from dataclasses import replace
from typing import TypeGuard

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from emperor.augmentations.adaptive_parameters._grouping.config import (
    GroupingConfig,
)
from emperor.augmentations.adaptive_parameters._grouping.options import (
    AdaptiveParameterGroupingScopeOptions,
    SummaryNormalizationOptions,
)
from emperor.augmentations.adaptive_parameters._grouping.plan import GroupPlan
from emperor.augmentations.adaptive_parameters._grouping.splitter import GroupSplitter
from emperor.augmentations.adaptive_parameters._grouping.validation import (
    GroupingValidator,
)
from emperor.config import ConfigBase
from emperor.nn import Module


class GrouperAbstract(Module):
    VALIDATOR = GroupingValidator

    def __init__(
        self,
        cfg: GroupingConfig,
        overrides: GroupingConfig | None = None,
    ):
        super().__init__()
        overridden = self._override_config(cfg, overrides)
        self.VALIDATOR.validate_grouping_value(overridden)
        self.input_layout = overridden
        self.cfg = self.__resolve_normalization_defaults(overridden)
        feature_dim = self.cfg.feature_dim
        self.VALIDATOR.validate_feature_dim(feature_dim)
        self.feature_dim = feature_dim
        self.scope = self.cfg.scope
        self.group_count = self.cfg.group_count
        self.sequence_length = self.cfg.sequence_length
        self.summary_normalization = self.cfg.summary_normalization
        self.rms_norm_epsilon = self.cfg.rms_norm_epsilon
        self.splitter = GroupSplitter(self.cfg)

    def __resolve_normalization_defaults(self, cfg: GroupingConfig) -> GroupingConfig:
        normalization = cfg.summary_normalization
        if normalization is None:
            normalization = SummaryNormalizationOptions.DISABLED
        epsilon = cfg.rms_norm_epsilon
        if normalization is SummaryNormalizationOptions.RMS_NORM and epsilon is None:
            epsilon = 1e-6
        return replace(
            cfg, summary_normalization=normalization, rms_norm_epsilon=epsilon
        )

    def _init_model(
        self,
        model_config: ConfigBase | None,
        input_dim: int,
        output_dim: int,
    ) -> nn.Module:
        self.VALIDATOR.validate_grouping_model_config(model_config)
        model = self._build_from_config(
            model_config, input_dim=input_dim, output_dim=output_dim
        )
        self.VALIDATOR.validate_model(model)
        return model

    def _init_normalizer(self) -> nn.Module:
        if self.summary_normalization is SummaryNormalizationOptions.RMS_NORM:
            return nn.RMSNorm(
                self.feature_dim,
                eps=self.rms_norm_epsilon,
                elementwise_affine=True,
            )
        return nn.Identity()

    def forward(self, input_rows: Tensor) -> tuple[Tensor, GroupPlan]:
        group_plan = self.split(input_rows)
        context = self.summarize(group_plan.grouped_members, group_plan.valid_members)
        return context, group_plan

    def split(
        self, input_rows: Tensor, *, sequence_length: int | None = None
    ) -> GroupPlan:
        if sequence_length is not None:
            return self.__split_at_sequence_length(input_rows, sequence_length)
        return self.__split_from_input_layout(input_rows)

    def __split_from_input_layout(self, input_rows: Tensor) -> GroupPlan:
        sequence_length = self.input_layout.effective_sequence_length()
        if self.__needs_balanced_groups(sequence_length):
            return self.splitter.split_balanced_groups(input_rows, sequence_length)
        if self.scope is AdaptiveParameterGroupingScopeOptions.ROWS:
            sequence_length = None
        return self.__split_at_sequence_length(input_rows, sequence_length)

    def __split_at_sequence_length(
        self, input_rows: Tensor, sequence_length: int | None
    ) -> GroupPlan:
        if sequence_length == self.sequence_length:
            return self.splitter.split(input_rows)
        config = replace(self.cfg, sequence_length=sequence_length)
        self.VALIDATOR.validate_grouping_value(config)
        return GroupSplitter(config).split(input_rows)

    def __needs_balanced_groups(self, sequence_length: int | None) -> TypeGuard[int]:
        return (
            sequence_length is not None
            and self.group_count is not None
            and sequence_length % self.group_count != 0
        )

    def summarize(self, X: Tensor, valid_members: Tensor | None = None) -> Tensor:
        grouped_tokens = X
        self.VALIDATOR.validate_summary_inputs(
            grouped_tokens, self.feature_dim, valid_members
        )
        summary = self._reduce(grouped_tokens, valid_members)
        context = self.__normalize_summary(summary)
        self.VALIDATOR.validate_output(context, grouped_tokens)
        return context.to(dtype=grouped_tokens.dtype)

    def _reduce(self, X: Tensor, valid_members: Tensor | None) -> Tensor:
        raise NotImplementedError(f"{type(self).__name__} must implement _reduce().")

    def __normalize_summary(self, summary: Tensor) -> Tensor:
        if self.summary_normalization is SummaryNormalizationOptions.DISABLED:
            return summary
        accumulator = self._accumulation_input(summary)
        return F.rms_norm(
            accumulator,
            self.normalizer.normalized_shape,
            self.normalizer.weight.to(dtype=accumulator.dtype),
            self.normalizer.eps,
        )

    def _accumulation_input(self, grouped_tokens: Tensor) -> Tensor:
        if grouped_tokens.dtype in (torch.float16, torch.bfloat16):
            return grouped_tokens.to(dtype=torch.float32)
        return grouped_tokens
