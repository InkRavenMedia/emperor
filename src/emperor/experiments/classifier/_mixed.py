"""Image-only predictions of the source dataset and its local class."""

from __future__ import annotations

from dataclasses import dataclass, fields, replace
from typing import ClassVar

import torch
from lightning import LightningModule
from torch import Tensor
from torch.nn import functional as F

from emperor.augmentations.adaptive_parameters import (
    AdaptiveParameterAugmentationConfig,
    GeneratorDynamicBiasConfig,
    MatrixWeightsMixtureConfig,
)
from emperor.config import ConfigBase, ModelConfig
from emperor.datasets.image.classification import MixedImageClassification
from emperor.experiments._auxiliary_loss import AuxiliaryLoss
from emperor.experiments.classifier._image_head import (
    ImageHeadBiasOptions,
    ImageHeadOptions,
    ImageHeadResidualOptions,
    build_image_head_projection_config,
    configure_image_head_generator,
)
from emperor.layers import (
    ActivationOptions,
    AdditiveResidualConfig,
    LastLayerBiasOptions,
    LayerConfig,
    LayerNormPositionOptions,
    LayerStackConfig,
    NormalizationOptions,
)
from emperor.linears import LinearLayerConfig

_DEFAULT_SOURCE_CLASSES = tuple(
    (name, source.num_classes)
    for name, source in MixedImageClassification.sources.items()
)
_DEFAULT_TEST_SOURCES = tuple(MixedImageClassification.sources)
MIXED_IMAGE_HEAD_FIELDS = (
    "mixed_image_head_option",
    "mixed_image_head_bank_size",
    "mixed_image_head_matrix_scorer_depth",
    "mixed_image_head_bias_generator_depth",
    "mixed_image_head_residual_option",
    "mixed_image_head_bias_option",
    "mixed_image_head_adaptive_config",
)


@dataclass
class MixedImageClassifierConfig(ModelConfig):
    """An image backbone with a single dataset-and-class output projection."""

    DEFAULT_NUM_EXPERTS: ClassVar[int] = 12
    DEFAULT_SCORER_NUM_LAYERS: ClassVar[int] = 1

    source_classes: tuple[tuple[str, int], ...] = _DEFAULT_SOURCE_CLASSES
    test_sources: tuple[str, ...] = _DEFAULT_TEST_SOURCES
    mixed_image_head_option: ImageHeadOptions = ImageHeadOptions.ADAPTIVE_LINEAR
    mixed_image_head_bank_size: int | None = None
    mixed_image_head_matrix_scorer_depth: int | None = None
    mixed_image_head_bias_generator_depth: int | None = None
    mixed_image_head_residual_option: ImageHeadResidualOptions | None = None
    mixed_image_head_bias_option: ImageHeadBiasOptions | None = None
    mixed_image_head_adaptive_config: AdaptiveParameterAugmentationConfig | None = None

    def __post_init__(self) -> None:
        super().__post_init__()
        for field in (
            "mixed_image_head_bank_size",
            "mixed_image_head_matrix_scorer_depth",
            "mixed_image_head_bias_generator_depth",
        ):
            value = getattr(self, field)
            if value is not None and (type(value) is not int or value < 1):
                raise ValueError(f"{field} must be a positive integer when set.")

    @property
    def source_names(self) -> tuple[str, ...]:
        return tuple(name for name, _ in self.source_classes)

    @staticmethod
    def validate_bank_size(num_experts: int) -> None:
        if type(num_experts) is not int or num_experts < 1:
            raise ValueError(
                "output_weight_mixture_num_experts must be a positive integer."
            )

    @staticmethod
    def validate_scorer_depth(num_layers: int) -> None:
        if type(num_layers) is not int or num_layers < 1:
            raise ValueError(
                "output_weight_mixture_scorer_num_layers must be a positive integer."
            )

    @classmethod
    def from_backbone(
        cls,
        config: ModelConfig,
        num_experts: int = DEFAULT_NUM_EXPERTS,
        *,
        scorer_num_layers: int = DEFAULT_SCORER_NUM_LAYERS,
        dataset: type[MixedImageClassification] = MixedImageClassification,
        source_names: tuple[str, ...] | None = None,
        mixed_image_head_option: ImageHeadOptions = ImageHeadOptions.ADAPTIVE_LINEAR,
        mixed_image_head_bank_size: int | None = None,
        mixed_image_head_matrix_scorer_depth: int | None = None,
        mixed_image_head_bias_generator_depth: int | None = None,
        mixed_image_head_residual_option: ImageHeadResidualOptions | None = None,
        mixed_image_head_bias_option: ImageHeadBiasOptions | None = None,
        mixed_image_head_adaptive_config: AdaptiveParameterAugmentationConfig
        | None = None,
    ) -> MixedImageClassifierConfig:
        cls.validate_bank_size(num_experts)
        cls.validate_scorer_depth(scorer_num_layers)
        stages = config.experiment_config
        if stages is None or config.hidden_dim is None:
            raise ValueError(
                "Mixed image classification requires classifier stages and a hidden dimension."
            )
        # Patch-based backbones name their readout output_config. Flattened
        # backbones name the same boundary output_model_config.
        field_name = (
            "output_config"
            if hasattr(stages, "output_config")
            else "output_model_config"
        )
        head = getattr(stages, field_name, None)
        if not isinstance(head, ConfigBase):
            raise ValueError(
                "Mixed image classification requires an output projection."
            )
        sources = dataset.selected_sources(source_names)
        output_dim = len(sources) + max(
            source.num_classes for source in sources.values()
        )
        values = {
            field.name: getattr(config, field.name) for field in fields(ModelConfig)
        }
        values["output_dim"] = output_dim
        mixed = cls(
            **values,
            source_classes=tuple(
                (name, source.num_classes) for name, source in sources.items()
            ),
            test_sources=tuple(
                name for name in dataset.test_sources if name in sources
            ),
            mixed_image_head_option=mixed_image_head_option,
            mixed_image_head_bank_size=(
                num_experts
                if mixed_image_head_bank_size is None
                else mixed_image_head_bank_size
            ),
            mixed_image_head_matrix_scorer_depth=(
                scorer_num_layers
                if mixed_image_head_matrix_scorer_depth is None
                else mixed_image_head_matrix_scorer_depth
            ),
            mixed_image_head_bias_generator_depth=mixed_image_head_bias_generator_depth,
            mixed_image_head_residual_option=mixed_image_head_residual_option,
            mixed_image_head_bias_option=mixed_image_head_bias_option,
            mixed_image_head_adaptive_config=mixed_image_head_adaptive_config,
        )
        return replace(
            mixed,
            experiment_config=replace(
                stages, **{field_name: mixed._build_output(head)}
            ),
        )

    def _build_output(self, head: ConfigBase) -> LayerConfig | LinearLayerConfig:
        template = LayerConfig.find_processing_linear_template(head)
        bias_flag = template is None or template.bias_flag is not False
        router_layer = LayerConfig(
            activation=ActivationOptions.DISABLED,
            dropout_probability=0.0,
            layer_norm_position=LayerNormPositionOptions.DISABLED,
            layer_model_config=LinearLayerConfig(bias_flag=True),
        )
        adaptive = self.mixed_image_head_adaptive_config
        bias_option = (
            self.mixed_image_head_bias_option if adaptive is not None else None
        )
        if (
            self.mixed_image_head_option is ImageHeadOptions.ADAPTIVE_LINEAR
            and adaptive is None
        ):
            bias_flag, adaptive = self._default_adaptive_augmentation(
                router_layer, bias_flag
            )
        projection = build_image_head_projection_config(
            self.mixed_image_head_option,
            LinearLayerConfig(
                input_dim=self.hidden_dim,
                output_dim=self.output_dim,
                bias_flag=bias_flag,
            ),
            adaptive,
            bias_option=bias_option,
        )
        # Expert ViTs consume tensors directly. The remaining packages use
        # LayerState for their readout, preserving auxiliary losses in the backbone.
        return (
            projection
            if isinstance(head, LinearLayerConfig)
            else replace(
                router_layer,
                input_dim=self.hidden_dim,
                output_dim=self.output_dim,
                layer_model_config=projection,
            )
        )

    def _default_adaptive_augmentation(
        self, router_layer: LayerConfig, bias_flag: bool
    ) -> tuple[bool, AdaptiveParameterAugmentationConfig]:
        scorer = self._generator_stack(
            router_layer,
            self.mixed_image_head_matrix_scorer_depth or self.DEFAULT_SCORER_NUM_LAYERS,
        )
        bias_option = self.mixed_image_head_bias_option
        bias_depth = self.mixed_image_head_bias_generator_depth
        bias = None
        if bias_option is ImageHeadBiasOptions.DISABLED:
            bias_flag = False
        elif bias_option is ImageHeadBiasOptions.STATIC:
            bias_flag = True
        elif bias_option is ImageHeadBiasOptions.GENERATED or bias_depth is not None:
            bias_flag = True
            bias = GeneratorDynamicBiasConfig(
                model_config=self._generator_stack(router_layer, bias_depth or 1)
            )
        return bias_flag, AdaptiveParameterAugmentationConfig(
            weight_config=MatrixWeightsMixtureConfig(
                num_experts=self.mixed_image_head_bank_size or self.DEFAULT_NUM_EXPERTS,
                model_config=scorer,
            ),
            bias_config=bias,
        )

    def _generator_stack(self, layer: LayerConfig, depth: int) -> LayerStackConfig:
        last_layer_bias_option = LastLayerBiasOptions.DEFAULT
        if depth > 1:
            layer = replace(
                layer,
                activation=ActivationOptions.GELU,
                layer_norm_position=LayerNormPositionOptions.BEFORE,
                normalization=NormalizationOptions.RMS_NORM,
                residual_config=AdditiveResidualConfig(),
            )
            last_layer_bias_option = LastLayerBiasOptions.DISABLED
        return configure_image_head_generator(
            LayerStackConfig(
                num_layers=depth,
                hidden_dim=self.hidden_dim,
                apply_output_postprocessing_flag=False,
                last_layer_bias_option=last_layer_bias_option,
                layer_config=layer,
            ),
            residual_option=self.mixed_image_head_residual_option,
        )


_ACCURACIES = ("dataset_accuracy", "class_accuracy", "pair_accuracy")
_MixedBatch = tuple[Tensor, Tensor, Tensor]


class MixedImageClassifier(LightningModule):
    """Predict the source dataset and local class from one shared image projection."""

    dataset_logit_count = len(_DEFAULT_SOURCE_CLASSES)
    local_class_logit_count = MixedImageClassification.num_classes - dataset_logit_count
    validation_macro_metrics = frozenset(
        ("validation/accuracy", *(f"validation/macro_{name}" for name in _ACCURACIES))
    )

    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder
        self.cfg = encoder.cfg
        source_classes = _DEFAULT_SOURCE_CLASSES
        self._test_sources = _DEFAULT_TEST_SOURCES
        if isinstance(self.cfg, MixedImageClassifierConfig):
            source_classes = self.cfg.source_classes
            self._test_sources = self.cfg.test_sources
        self._source_names = tuple(name for name, _ in source_classes)
        self.dataset_logit_count = len(source_classes)
        self.local_class_logit_count = max(count for _, count in source_classes)
        self._auxiliary_loss = AuxiliaryLoss("Mixed image classification")
        self.register_buffer(
            "_class_counts",
            torch.tensor([count for _, count in source_classes]),
            persistent=False,
        )
        # Local accumulators stay outside DDP's buffer broadcast between batches.
        self._train_totals: Tensor | None = None
        self._restored_train_metrics: dict[str, Tensor] = {}
        self.validation_has_partial_coverage = False

    def forward(self, images: Tensor) -> Tensor | tuple[Tensor, Tensor]:
        return self.encoder(images)

    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=self.encoder.learning_rate)

    def _new_totals(self) -> Tensor:
        dtype = torch.float32 if self.device.type == "mps" else torch.float64
        return torch.zeros(self.dataset_logit_count, 8, device=self.device, dtype=dtype)

    def _step(self, batch: _MixedBatch, totals: Tensor) -> Tensor:
        images, dataset_ids, labels = batch
        count = labels.numel()
        # An empty distributed tail still visits every parameter for backward.
        inputs = images if count else images.new_zeros((1, *images.shape[1:]))
        output = self(inputs)
        logits, auxiliary = output if isinstance(output, tuple) else (output, None)
        auxiliary_loss = self._auxiliary_loss.resolve(auxiliary, reference=logits)
        if not count:
            return (logits.sum() + auxiliary_loss) * 0

        dataset_scores = logits[:, : self.dataset_logit_count]
        class_scores = logits[:, self.dataset_logit_count :]
        dataset_losses = F.cross_entropy(dataset_scores, dataset_ids, reduction="none")
        class_losses = F.cross_entropy(class_scores, labels, reduction="none")
        with torch.no_grad():
            predicted_sources = dataset_scores.argmax(1)
            predicted_classes = class_scores.argmax(1)
            source_hits = predicted_sources == dataset_ids
            class_hits = predicted_classes == labels
            invalid_pairs = predicted_classes >= self._class_counts[predicted_sources]
            observations = torch.stack(
                (
                    torch.ones_like(labels),
                    source_hits,
                    class_hits,
                    source_hits & class_hits,
                    invalid_pairs,
                    dataset_losses,
                    class_losses,
                    auxiliary_loss.expand_as(labels),
                ),
                dim=1,
            )
            totals.index_add_(0, dataset_ids, observations.to(totals.dtype))
        return dataset_losses.mean() + class_losses.mean() + auxiliary_loss

    def _metrics(self, totals: Tensor, stage: str) -> dict[str, float]:
        if torch.distributed.is_initialized():
            torch.distributed.all_reduce(totals)
        # Transfer once per logging interval, after combining all ranks.
        totals = totals.cpu()
        metrics = {}
        macro = dict.fromkeys(_ACCURACIES, 0.0)
        expected_sources = self._test_sources if stage == "test" else self._source_names
        source_count = 0
        for name, row in zip(self._source_names, totals.tolist(), strict=True):
            (
                count,
                source_hits,
                class_hits,
                pair_hits,
                _,
                dataset_loss,
                class_loss,
                _,
            ) = row
            if not count or name not in expected_sources:
                continue
            source_count += 1
            for metric, hits in zip(
                _ACCURACIES, (source_hits, class_hits, pair_hits), strict=True
            ):
                accuracy = hits / count
                metrics[f"{stage}/{name}/{metric}"] = accuracy
                macro[metric] += accuracy
            metrics[f"{stage}/{name}/loss"] = (dataset_loss + class_loss) / count
        if source_count and source_count == len(expected_sources):
            for metric, total in macro.items():
                metrics[f"{stage}/macro_{metric}"] = total / source_count
            metrics[f"{stage}/accuracy"] = metrics[f"{stage}/macro_pair_accuracy"]

        count, _, _, _, invalid, dataset_loss, class_loss, auxiliary = totals.sum(
            0
        ).tolist()
        if count:
            metrics[f"{stage}/dataset_loss"] = dataset_loss / count
            metrics[f"{stage}/class_loss"] = class_loss / count
            metrics[f"{stage}/auxiliary_loss"] = auxiliary / count
            metrics[f"{stage}/loss"] = (dataset_loss + class_loss + auxiliary) / count
            metrics[f"{stage}/invalid_pair_rate"] = invalid / count
        return metrics

    def training_step(self, batch: _MixedBatch, batch_idx: int) -> Tensor:
        if self._train_totals is None:
            self._train_totals = self._new_totals()
        loss = self._step(batch, self._train_totals)
        if torch.distributed.is_initialized():
            local_count = batch[1].numel()
            global_count = batch[1].new_tensor(local_count)
            torch.distributed.all_reduce(global_count)
            loss = loss * (
                local_count * torch.distributed.get_world_size() / global_count
            )
        return loss

    def _publish_training_interval(self, step: int) -> None:
        if self._train_totals is None:
            return
        self._train_epoch_totals += self._train_totals
        metrics = self._metrics(self._train_totals, "train")
        self._train_totals = None
        # Log sparse source series at their actual optimizer step. Lightning's
        # step cache would otherwise replay an absent source's previous value.
        if self.trainer.is_global_zero:
            for logger in self.loggers:
                logger.log_metrics(metrics, step=step)

    def on_before_optimizer_step(self, optimizer) -> None:
        step = self.global_step + 1
        interval = self.trainer.log_every_n_steps
        if interval and step % interval == 0:
            self._publish_training_interval(step)

    def on_save_checkpoint(self, checkpoint: dict) -> None:
        if not hasattr(self, "_train_epoch_totals"):
            return
        saved = {}
        for name, totals in (
            ("epoch", self._train_epoch_totals),
            ("interval", self._train_totals),
        ):
            if totals is not None:
                combined = totals.clone()
                if torch.distributed.is_initialized():
                    torch.distributed.all_reduce(combined)
                saved[name] = combined.cpu()
        checkpoint["mixed_image_training_metrics"] = saved

    def on_load_checkpoint(self, checkpoint: dict) -> None:
        self._restored_train_metrics = checkpoint.get(
            "mixed_image_training_metrics", {}
        )

    def on_train_start(self) -> None:
        # A mid-epoch restart skips on_train_epoch_start. Give the saved global
        # sums to rank zero only so the next reduction counts them once.
        self._train_epoch_totals = self._new_totals()
        self._train_totals = None
        if "epoch" in self._restored_train_metrics and self.trainer.is_global_zero:
            self._train_epoch_totals.copy_(self._restored_train_metrics["epoch"])
        if "interval" in self._restored_train_metrics:
            self._train_totals = self._new_totals()
            if self.trainer.is_global_zero:
                self._train_totals.copy_(self._restored_train_metrics["interval"])
        self._restored_train_metrics = {}

    def on_train_epoch_start(self) -> None:
        self._train_epoch_totals = self._new_totals()
        self._train_totals = None

    def on_train_epoch_end(self) -> None:
        self._publish_training_interval(self.global_step)
        # Expose full-epoch summaries to result receipts and callbacks. Only
        # the interval measurements above belong on the training curves.
        self.log_dict(
            self._metrics(self._train_epoch_totals.clone(), "train"),
            logger=False,
            batch_size=1,
        )

    def on_validation_epoch_start(self) -> None:
        self._evaluation_totals = self._new_totals()

    def on_test_epoch_start(self) -> None:
        self._evaluation_totals = self._new_totals()

    def validation_step(self, batch: _MixedBatch, batch_idx: int) -> Tensor:
        return self._step(batch, self._evaluation_totals)

    def test_step(self, batch: _MixedBatch, batch_idx: int) -> Tensor:
        return self._step(batch, self._evaluation_totals)

    def on_validation_epoch_end(self) -> None:
        metrics = self._metrics(self._evaluation_totals, "validation")
        # _metrics has combined the observation counts across all devices.
        self.validation_has_partial_coverage = bool(
            (self._evaluation_totals[:, 0] == 0).any()
        )
        self.log_dict(metrics, batch_size=1)

    def on_test_epoch_end(self) -> None:
        self.log_dict(self._metrics(self._evaluation_totals, "test"), batch_size=1)
