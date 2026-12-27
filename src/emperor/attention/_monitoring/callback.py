from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, cast

from lightning.pytorch.callbacks import Callback

from emperor.attention._monitoring.diagnostics import (
    AttentionDiagnosticMetrics,
    AttentionDiagnostics,
    AttentionMonitorAdapter,
    AttentionObservation,
)
from emperor.attention._monitoring.manager import AttentionDiagnosticsTrackerManager
from emperor.attention._monitoring.validation import AttentionMonitorValidator
from emperor.monitoring import (
    MonitorEmissionPolicy,
    MonitorTensorHistory,
)

if TYPE_CHECKING:
    from lightning import LightningModule, Trainer
    from torch.nn import Module


@dataclass(frozen=True)
class _AttentionTrackingContext:
    pl_module: LightningModule
    module_name: str
    metric_prefix: str
    metrics: AttentionDiagnosticMetrics
    experiment: object | None
    global_step: int


class AttentionMonitorCallback(Callback):
    VALIDATOR = AttentionMonitorValidator

    DEAD_HEAD_ENTROPY_FLOOR = AttentionDiagnostics.DEAD_HEAD_ENTROPY_FLOOR

    def __init__(
        self,
        log_every_n_steps: int = 100,
        history_size: int = 128,
        log_per_head_scalars: bool = False,
    ) -> None:
        super().__init__()
        self.VALIDATOR.validate_positive_integer("log_every_n_steps", log_every_n_steps)
        self.VALIDATOR.validate_positive_integer("history_size", history_size)
        self.log_every_n_steps = log_every_n_steps
        self.history_size = history_size
        self.log_per_head_scalars = log_per_head_scalars
        self._tracker_manager = AttentionDiagnosticsTrackerManager()
        self._diagnostics = AttentionDiagnostics()
        self._entropy_history: dict[str, MonitorTensorHistory] = {}
        self._max_probability_history: dict[str, MonitorTensorHistory] = {}
        self._emission_policy = MonitorEmissionPolicy()

    def on_fit_start(self, trainer: Trainer, pl_module: LightningModule) -> None:
        from emperor.attention._base import MultiHeadAttentionAbstract
        from emperor.attention._token_mixer import TokenMixer
        from emperor.attention._variants.mixer.layer import MixerAttention

        attention_runtime_types = (
            MultiHeadAttentionAbstract,
            MixerAttention,
            TokenMixer,
        )

        self.__cleanup()
        try:
            named_modules = cast(
                "Iterator[tuple[str, Module]]", pl_module.named_modules()
            )
            for module_name, attention_module in named_modules:
                if isinstance(attention_module, attention_runtime_types):
                    self.__attach_attention_module(
                        module_name,
                        attention_module,
                        pl_module,
                    )
        except BaseException:
            self.__cleanup()
            raise

    def __attach_attention_module(
        self,
        module_name: str,
        attention_module: Module,
        pl_module: LightningModule,
    ) -> None:
        adapter = AttentionMonitorAdapter.for_module(attention_module)
        self._entropy_history[module_name] = MonitorTensorHistory(self.history_size)
        self._max_probability_history[module_name] = MonitorTensorHistory(
            self.history_size
        )

        self._tracker_manager.attach(
            module_name,
            attention_module,
            partial(self.__should_sample, pl_module),
            partial(self.__emit_observation, pl_module, adapter),
            adapter,
        )

    def __emit_observation(
        self,
        pl_module: LightningModule,
        adapter: AttentionMonitorAdapter,
        module_name: str,
        attention_module: Module,
        observation: AttentionObservation,
    ) -> None:
        context = self.__build_tracking_context(
            pl_module,
            module_name,
            attention_module,
            observation,
            adapter,
        )
        self.__track_attention_observation(context)

    def __should_sample(self, pl_module: LightningModule) -> bool:
        return getattr(pl_module, "global_step", 0) % self.log_every_n_steps == 0

    def __build_tracking_context(
        self,
        pl_module: LightningModule,
        module_name: str,
        attention_module: Module,
        observation: AttentionObservation,
        adapter: AttentionMonitorAdapter,
    ) -> _AttentionTrackingContext:
        metrics = self._diagnostics.calculate(
            observation,
            num_heads=int(getattr(attention_module, "num_heads", 0) or 0),
            configured_dropout_probability=float(
                getattr(attention_module, "dropout_probability", 0.0)
            ),
            monitor_adapter=adapter,
        )
        experiment = getattr(getattr(pl_module, "logger", None), "experiment", None)
        return _AttentionTrackingContext(
            pl_module=pl_module,
            module_name=module_name,
            metric_prefix=f"{module_name}/attention",
            metrics=metrics,
            experiment=experiment,
            global_step=getattr(pl_module, "global_step", 0),
        )

    def __track_attention_observation(
        self,
        context: _AttentionTrackingContext,
    ) -> None:
        self.__track_query_norm_mean(context)
        self.__track_key_norm_mean(context)
        self.__track_value_norm_mean(context)
        self.__track_output_norm(context)
        self.__track_auxiliary_loss(context)
        self.__track_configured_dropout_probability(context)
        self.__track_mask_coverage(context)
        self.__track_token_padding_fraction(context)
        self.__track_finite_raw_attention_logit_mean(context)
        self.__track_finite_raw_attention_logit_std(context)
        self.__track_pre_dropout_entropy_mean(context)
        self.__track_pre_dropout_max_probability_mean(context)
        self.__track_entropy_mean(context)
        self.__track_max_probability_mean(context)
        self.__track_dead_head_fraction(context)
        self.__track_per_head_entropy(context)
        self.__track_per_head_max_probability(context)
        self.__track_entropy_history(context)
        self.__track_max_probability_history(context)
        self.__track_entropy_histogram(context)
        self.__track_entropy_heatmap(context)
        self.__track_max_probability_histogram(context)
        self.__track_max_probability_heatmap(context)
        self.__track_dropout_zero_fraction(context)
        self.__track_weight_zero_fraction(context)

    @staticmethod
    def __track_query_norm_mean(context: _AttentionTrackingContext) -> None:
        query_norm_mean = context.metrics.query_norm_mean
        if query_norm_mean is not None:
            context.pl_module.log(
                f"{context.metric_prefix}/q_norm_mean",
                query_norm_mean,
            )

    @staticmethod
    def __track_key_norm_mean(context: _AttentionTrackingContext) -> None:
        key_norm_mean = context.metrics.key_norm_mean
        if key_norm_mean is not None:
            context.pl_module.log(
                f"{context.metric_prefix}/k_norm_mean",
                key_norm_mean,
            )

    @staticmethod
    def __track_value_norm_mean(context: _AttentionTrackingContext) -> None:
        value_norm_mean = context.metrics.value_norm_mean
        if value_norm_mean is not None:
            context.pl_module.log(
                f"{context.metric_prefix}/v_norm_mean",
                value_norm_mean,
            )

    @staticmethod
    def __track_output_norm(context: _AttentionTrackingContext) -> None:
        output_norm = context.metrics.output_norm
        if output_norm is not None:
            context.pl_module.log(f"{context.metric_prefix}/output_norm", output_norm)

    @staticmethod
    def __track_auxiliary_loss(context: _AttentionTrackingContext) -> None:
        auxiliary_loss = context.metrics.auxiliary_loss
        if auxiliary_loss is not None:
            context.pl_module.log(
                f"{context.metric_prefix}/auxiliary_loss",
                auxiliary_loss,
            )

    @staticmethod
    def __track_configured_dropout_probability(
        context: _AttentionTrackingContext,
    ) -> None:
        context.pl_module.log(
            f"{context.metric_prefix}/configured_dropout_probability",
            context.metrics.configured_dropout_probability,
        )

    @staticmethod
    def __track_mask_coverage(context: _AttentionTrackingContext) -> None:
        context.pl_module.log(
            f"{context.metric_prefix}/mask_coverage",
            context.metrics.mask_coverage,
        )

    @staticmethod
    def __track_token_padding_fraction(context: _AttentionTrackingContext) -> None:
        fraction = context.metrics.token_padding_fraction
        if fraction is not None:
            context.pl_module.log(
                f"{context.metric_prefix}/token_padding_fraction", fraction
            )

    @staticmethod
    def __track_finite_raw_attention_logit_mean(
        context: _AttentionTrackingContext,
    ) -> None:
        mean = context.metrics.finite_raw_attention_logit_mean
        if mean is not None:
            context.pl_module.log(
                f"{context.metric_prefix}/finite_raw_logit_mean",
                mean,
            )

    @staticmethod
    def __track_finite_raw_attention_logit_std(
        context: _AttentionTrackingContext,
    ) -> None:
        standard_deviation = context.metrics.finite_raw_attention_logit_std
        if standard_deviation is not None:
            context.pl_module.log(
                f"{context.metric_prefix}/finite_raw_logit_std",
                standard_deviation,
            )

    @staticmethod
    def __track_pre_dropout_entropy_mean(
        context: _AttentionTrackingContext,
    ) -> None:
        per_head_entropy = context.metrics.pre_dropout_per_head_entropy
        if per_head_entropy is not None:
            context.pl_module.log(
                f"{context.metric_prefix}/pre_dropout_entropy_mean",
                per_head_entropy.mean(),
            )

    @staticmethod
    def __track_pre_dropout_max_probability_mean(
        context: _AttentionTrackingContext,
    ) -> None:
        per_head_maximum = context.metrics.pre_dropout_per_head_max_probability
        if per_head_maximum is not None:
            context.pl_module.log(
                f"{context.metric_prefix}/pre_dropout_max_probability_mean",
                per_head_maximum.mean(),
            )

    @staticmethod
    def __track_entropy_mean(context: _AttentionTrackingContext) -> None:
        per_head_entropy = context.metrics.per_head_entropy
        if per_head_entropy is not None:
            context.pl_module.log(
                f"{context.metric_prefix}/"
                f"{AttentionMonitorCallback.__weight_metric_prefix(context)}"
                "entropy_mean",
                per_head_entropy.mean(),
            )

    @staticmethod
    def __track_max_probability_mean(context: _AttentionTrackingContext) -> None:
        per_head_max_probability = context.metrics.per_head_max_probability
        if per_head_max_probability is not None:
            context.pl_module.log(
                f"{context.metric_prefix}/"
                f"{AttentionMonitorCallback.__weight_metric_prefix(context)}"
                "max_probability_mean",
                per_head_max_probability.mean(),
            )

    def __track_dead_head_fraction(self, context: _AttentionTrackingContext) -> None:
        per_head_entropy = context.metrics.per_head_entropy
        if per_head_entropy is not None:
            context.pl_module.log(
                f"{context.metric_prefix}/{self.__weight_metric_prefix(context)}"
                "dead_head_fraction",
                (per_head_entropy <= self.DEAD_HEAD_ENTROPY_FLOOR).float().mean(),
            )

    def __track_per_head_entropy(self, context: _AttentionTrackingContext) -> None:
        per_head_entropy = context.metrics.per_head_entropy
        if not self.log_per_head_scalars or per_head_entropy is None:
            return
        metric_name = f"{self.__weight_metric_prefix(context)}entropy"
        for head_index, entropy in enumerate(per_head_entropy):
            context.pl_module.log(
                f"{context.metric_prefix}/head_{head_index}/{metric_name}",
                entropy,
            )

    def __track_per_head_max_probability(
        self,
        context: _AttentionTrackingContext,
    ) -> None:
        per_head_max_probability = context.metrics.per_head_max_probability
        if not self.log_per_head_scalars or per_head_max_probability is None:
            return
        metric_name = f"{self.__weight_metric_prefix(context)}max_probability"
        for head_index, max_probability in enumerate(per_head_max_probability):
            context.pl_module.log(
                f"{context.metric_prefix}/head_{head_index}/{metric_name}",
                max_probability,
            )

    def __track_entropy_history(self, context: _AttentionTrackingContext) -> None:
        if not self.__can_track_exact_weight_history(context):
            return
        per_head_entropy = context.metrics.per_head_entropy
        assert per_head_entropy is not None
        self._entropy_history[context.module_name].append(per_head_entropy)

    def __track_max_probability_history(
        self,
        context: _AttentionTrackingContext,
    ) -> None:
        if not self.__can_track_exact_weight_history(context):
            return
        per_head_max_probability = context.metrics.per_head_max_probability
        assert per_head_max_probability is not None
        self._max_probability_history[context.module_name].append(
            per_head_max_probability
        )

    def __track_entropy_histogram(self, context: _AttentionTrackingContext) -> None:
        if not self.__can_emit_exact_weight_visual(context):
            return
        per_head_entropy = context.metrics.per_head_entropy
        assert per_head_entropy is not None
        self._emission_policy.emit_histogram(
            context.experiment,
            f"{context.metric_prefix}/histogram/entropy_by_head",
            per_head_entropy,
            context.global_step,
        )

    def __track_entropy_heatmap(self, context: _AttentionTrackingContext) -> None:
        if not self.__can_emit_exact_weight_visual(context):
            return
        self._emission_policy.emit_history_heatmap(
            context.experiment,
            f"{context.metric_prefix}/heatmap/entropy_by_head",
            self._entropy_history[context.module_name],
            context.global_step,
        )

    def __track_max_probability_histogram(
        self,
        context: _AttentionTrackingContext,
    ) -> None:
        if not self.__can_emit_exact_weight_visual(context):
            return
        per_head_max_probability = context.metrics.per_head_max_probability
        assert per_head_max_probability is not None
        self._emission_policy.emit_histogram(
            context.experiment,
            f"{context.metric_prefix}/histogram/max_probability_by_head",
            per_head_max_probability,
            context.global_step,
        )

    def __track_max_probability_heatmap(
        self,
        context: _AttentionTrackingContext,
    ) -> None:
        if not self.__can_emit_exact_weight_visual(context):
            return
        self._emission_policy.emit_history_heatmap(
            context.experiment,
            f"{context.metric_prefix}/heatmap/max_probability_by_head",
            self._max_probability_history[context.module_name],
            context.global_step,
        )

    @staticmethod
    def __track_dropout_zero_fraction(context: _AttentionTrackingContext) -> None:
        dropout_zero_fraction = context.metrics.dropout_zero_fraction
        if dropout_zero_fraction is not None:
            context.pl_module.log(
                f"{context.metric_prefix}/dropout_zero_fraction",
                dropout_zero_fraction,
            )

    @staticmethod
    def __track_weight_zero_fraction(context: _AttentionTrackingContext) -> None:
        fraction = context.metrics.weight_zero_fraction
        if fraction is not None:
            context.pl_module.log(
                f"{context.metric_prefix}/weight_zero_fraction", fraction
            )

    @staticmethod
    def __weight_metric_prefix(context: _AttentionTrackingContext) -> str:
        return "approximate_" if context.metrics.weight_source == "approximate" else ""

    def __can_track_exact_weight_history(
        self,
        context: _AttentionTrackingContext,
    ) -> bool:
        return (
            context.metrics.weight_source == "exact"
            and context.metrics.per_head_entropy is not None
            and context.metrics.per_head_max_probability is not None
            and context.module_name in self._entropy_history
            and context.module_name in self._max_probability_history
        )

    def __can_emit_exact_weight_visual(
        self,
        context: _AttentionTrackingContext,
    ) -> bool:
        return context.experiment is not None and self.__can_track_exact_weight_history(
            context
        )

    def on_fit_end(self, trainer: Trainer, pl_module: LightningModule) -> None:
        self.__cleanup()

    def on_exception(
        self,
        trainer: Trainer,
        pl_module: LightningModule,
        exception: BaseException,
    ) -> None:
        self.__cleanup()

    def __cleanup(self) -> None:
        self._tracker_manager.detach()
        self._entropy_history.clear()
        self._max_probability_history.clear()
        self._emission_policy.clear()
