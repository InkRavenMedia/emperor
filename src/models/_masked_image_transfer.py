from collections.abc import Mapping
from pathlib import Path

import torch
from torch import Tensor

from emperor.experiments.classifier import (
    ClassifierExperiment,
    JointImageClassifier,
    MixedImageClassifier,
)

_FRESH_COUNTERS = {
    "atrophy_counter",
    "batch_counter",
    "decay_step",
    "escape_counts",
    "forwards_since_last_growth",
    "forward_call_progress",
    "num_batches_tracked",
    "total_growth_count",
    "warmup_remaining_steps",
    "warmup_step",
}


def transfer_pretrained_backbone(checkpoint_path: Path, model: object) -> None:
    """Copy the matching native image backbone into an independently initialized classifier."""
    classifier = (
        model.encoder
        if isinstance(model, (JointImageClassifier, MixedImageClassifier))
        else model
    )
    package_key = getattr(classifier, "image_model_package", None)
    if not isinstance(classifier, ClassifierExperiment) or not isinstance(
        package_key, str
    ):
        raise ValueError(
            "Backbone transfer requires a native supervised image classifier."
        )
    checkpoint = torch.load(
        checkpoint_path, map_location="cpu", weights_only=True, mmap=True
    )
    if (
        not isinstance(checkpoint, Mapping)
        or checkpoint.get("emperor_pretraining_task") != "masked-image-pretraining"
    ):
        raise ValueError("Expected a masked-image-pretraining checkpoint.")
    source = checkpoint.get("state_dict")
    if not isinstance(source, Mapping) or not all(isinstance(k, str) for k in source):
        raise ValueError("The masked-image checkpoint requires a model state_dict.")
    if not any(k.startswith("decoder.") for k in source):
        raise ValueError("The masked-image checkpoint has no reconstruction decoder.")
    if "emperor_pretraining_package" in checkpoint:
        source_package = checkpoint["emperor_pretraining_package"]
    elif any(key.startswith("encoder.transformer.cluster.neuron_") for key in source):
        # The original clustered ViT was the sole masked-image checkpoint producer
        # before the package marker existed. Its cluster state has a distinct prefix.
        source_package = "vit/expert_linear_adaptive_cluster"
    else:
        raise ValueError("Masked-image checkpoint has no recognized source package.")
    if source_package != package_key:
        raise ValueError(
            f"Pretrained checkpoint package {source_package!r} does not match target {package_key!r}."
        )

    # Optional monitoring attaches usage buffers during a fit. These observations
    # are independent of the model's architecture and of the new classifier.
    target = {
        f"encoder.{key}": value
        for key, value in classifier.state_dict().items()
        if not key.startswith(("output.", "output_model.", "metrics.", "loss_fn."))
        and "._usage_tracker." not in key
    }
    source_keys = {
        key
        for key in source
        if not key.startswith("decoder.") and "._usage_tracker." not in key
    }
    if target.keys() != source_keys:
        raise ValueError(
            "Pretrained backbone names differ from the classifier: "
            f"missing={sorted(target.keys() - source_keys)}, "
            f"unexpected={sorted(source_keys - target.keys())}."
        )
    for key, destination in target.items():
        value = source[key]
        if not isinstance(value, Tensor) or value.shape != destination.shape:
            raise ValueError(f"Pretrained backbone tensor shape mismatch for {key!r}.")
        if (
            value.is_meta
            or value.layout != destination.layout
            or value.dtype != destination.dtype
        ):
            raise ValueError(
                f"Pretrained backbone tensor storage or dtype mismatch for {key!r}."
            )

    # Validate the complete mapping before writing. Copy existing model tensors
    # in place so the fresh classifier keeps its parameter identities.
    with torch.no_grad():
        for key, destination in target.items():
            if key.rsplit(".", 1)[-1] not in _FRESH_COUNTERS:
                destination.copy_(source[key])
