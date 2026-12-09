"""Masked-pixel reconstruction using the selected classifier's native features."""

import hashlib
import math
from typing import TYPE_CHECKING, cast

import torch
import torch.nn.functional as F
from lightning import LightningModule
from torch import Tensor, nn

from emperor.augmentations.adaptive_parameters import AdaptiveLinearLayerConfig
from emperor.patch import ConvPatchEmbeddingConfig, LinearPatchEmbeddingConfig
from models._masked_image_decoder import resolve_reconstruction_head

if TYPE_CHECKING:
    from emperor.experiments.classifier import MaskedImageModelConfig
    from emperor.layers import LayerState
    from emperor.linears import LinearLayerConfig


class MaskedImageReadout:
    """Mask images and decode native features with the original patch geometry."""

    decoder: nn.Module | None

    def _build_image_decoder(
        self,
        config: "MaskedImageModelConfig",
        head: "LinearLayerConfig | None" = None,
    ) -> None:
        self.channels = config.image_channels
        self.mask_ratio = config.mask_ratio
        self.mask_block_size = config.mask_block_size
        patch = getattr(config.experiment_config, "patch_config", None)
        self.patch_size = patch.patch_size if patch is not None else None
        if patch is not None:
            self.prefix_tokens = int(patch.class_token_flag is not False)
            if isinstance(patch, ConvPatchEmbeddingConfig):
                geometry = patch.conv_stack_config.layer_config.layer_model_config
            elif isinstance(patch, LinearPatchEmbeddingConfig):
                geometry = patch
            else:
                raise TypeError(
                    "Masked image reconstruction requires an image patch embedding."
                )
            self.stride = geometry.stride
            self.padding = geometry.padding
        rows_per_image = (
            1
            if self.patch_size is None
            else math.prod(self._patch_grid(config.image_height, config.image_width))
        )
        if head is None:
            head = resolve_reconstruction_head(config, rows_per_image=rows_per_image)
        self.grouped_rows_per_image = None
        if isinstance(head, AdaptiveLinearLayerConfig):
            self.decoder = head.build()
            if head.adaptive_augmentation_config.grouping_config is not None:
                self.grouped_rows_per_image = rows_per_image
        else:
            self.decoder = nn.Linear(
                head.input_dim, head.output_dim, bias=head.bias_flag
            )

    def _patch_grid(self, height: int, width: int) -> tuple[int, int]:
        rows = (height + 2 * self.padding - self.patch_size) // self.stride + 1
        columns = (width + 2 * self.padding - self.patch_size) // self.stride + 1
        return rows, columns

    def spatial_mask(self, images: Tensor, *, deterministic: bool) -> Tensor:
        """Return one boolean mask per image, shared across channels and overlapping patches."""
        batch, _, height, width = images.shape
        block = self.mask_block_size
        rows, columns = math.ceil(height / block), math.ceil(width / block)
        block_count = rows * columns
        if block_count < 2:
            raise ValueError("Masking requires at least two spatial blocks per image.")
        hidden_count = min(
            block_count - 1, max(1, round(block_count * self.mask_ratio))
        )
        if deterministic:
            # Identical input gets the same held-out mask across batches, ranks and restarts.
            originals = (
                images.detach().to(device="cpu", dtype=torch.float32).contiguous()
            )
            scores = torch.empty(batch, block_count, device="cpu")
            for image, row in zip(originals, scores, strict=True):
                digest = hashlib.blake2b(
                    image.numpy().tobytes(), digest_size=8
                ).digest()
                generator = torch.Generator(device="cpu").manual_seed(
                    int.from_bytes(digest, "little")
                )
                row.uniform_(generator=generator)
            scores = scores.to(images.device)
        else:
            scores = torch.rand(batch, block_count, device=images.device)
        selected = scores.topk(hidden_count, dim=1).indices
        blocks = torch.zeros_like(scores, dtype=torch.bool).scatter_(1, selected, True)
        mask = blocks.reshape(batch, 1, rows, columns)
        return mask.repeat_interleave(block, 2).repeat_interleave(block, 3)[
            :, :, :height, :width
        ]

    def _mask_image(self, images: Tensor, mask: Tensor) -> Tensor:
        if images.ndim != 4 or images.size(1) != self.channels:
            raise ValueError(
                f"Expected images shaped [batch, {self.channels}, height, width]."
            )
        height, width = images.shape[-2:]
        if mask.dtype != torch.bool or mask.shape != (images.size(0), 1, height, width):
            raise ValueError(
                "Expected a boolean pixel mask shaped [batch, 1, height, width]."
            )
        return images.masked_fill(mask, 0)

    def _decode_image(self, features: Tensor, images: Tensor) -> Tensor:
        decoder = self.decoder
        assert decoder is not None
        if self.patch_size is None:
            return decoder(features).reshape_as(images)
        height, width = images.shape[-2:]
        rows, columns = self._patch_grid(height, width)
        tokens = features[:, self.prefix_tokens :]
        if tokens.size(1) != rows * columns:
            raise ValueError(
                "Reconstruction requires one encoded token per original image patch."
            )
        if isinstance(decoder, nn.Linear):
            decoded = decoder(tokens)
        else:
            if (
                self.grouped_rows_per_image is not None
                and tokens.size(1) != self.grouped_rows_per_image
            ):
                raise ValueError(
                    "Reconstruction grouping requires the configured patch count per image."
                )
            decoded_rows = decoder(tokens.flatten(0, 1))
            decoded = decoded_rows.unflatten(0, tokens.shape[:2])
        patches = decoded.transpose(1, 2)
        geometry = dict(
            output_size=(height, width),
            kernel_size=self.patch_size,
            padding=self.padding,
            stride=self.stride,
        )
        image_sum = F.fold(patches, **geometry)
        coverage = F.fold(
            patches.new_ones((1, self.patch_size**2, rows * columns)), **geometry
        )
        if (coverage == 0).any():
            raise ValueError(
                "Image patch geometry leaves pixels uncovered for reconstruction."
            )
        return image_sum / coverage


class MaskedImagePretrainer(MaskedImageReadout, LightningModule):
    def __init__(
        self,
        config: "MaskedImageModelConfig",
        model_class,
        *,
        package_key: str,
    ) -> None:
        super().__init__()
        self.package_key = package_key
        self.cfg = config
        self.encoder = model_class.masked_backbone_type()
        self.encoder.build_backbone(config)
        self._build_image_decoder(config)

    def reconstruct(self, images: Tensor, mask: Tensor) -> tuple[Tensor, Tensor | None]:
        """Decode masked native features into an image with the source channel count."""
        encoded = cast("LayerState", self.encoder(self._mask_image(images, mask)))
        return self._decode_image(encoded.hidden, images), encoded.loss

    def forward(self, images: Tensor) -> Tensor:
        mask = self.spatial_mask(images, deterministic=not self.training)
        reconstructed, _ = self.reconstruct(images, mask)
        return reconstructed

    def _step(self, batch, stage: str) -> Tensor:
        images = batch if isinstance(batch, Tensor) else batch[0]
        # A global mixed-image tail can have an empty local rank.
        inputs = images if images.size(0) else images.new_zeros((1, *images.shape[1:]))
        mask = self.spatial_mask(inputs, deterministic=stage != "train")
        prediction, auxiliary = self.reconstruct(inputs, mask)
        masked_errors = (prediction - inputs).masked_select(mask).abs()
        reconstruction = masked_errors.mean()
        auxiliary = reconstruction.new_zeros(()) if auxiliary is None else auxiliary
        local_count = masked_errors.numel() if images.size(0) else 0
        if stage == "train" and torch.distributed.is_initialized():
            global_count = inputs.new_tensor(local_count, dtype=torch.long)
            torch.distributed.all_reduce(global_count)
            scale = (
                local_count
                * torch.distributed.get_world_size()
                / global_count.clamp_min(1)
            )
            reconstruction = reconstruction * scale
            auxiliary = auxiliary * scale
        elif not local_count:
            reconstruction = reconstruction * 0
            auxiliary = auxiliary * 0
        loss = reconstruction + auxiliary
        self.log_dict(
            {
                f"{stage}/reconstruction_loss": reconstruction,
                f"{stage}/auxiliary_loss": auxiliary,
                f"{stage}/loss": loss,
            },
            on_step=stage == "train",
            on_epoch=stage != "train",
            sync_dist=True,
            batch_size=local_count,
        )
        return loss

    def training_step(self, batch, batch_idx: int) -> Tensor:
        return self._step(batch, "train")

    def validation_step(self, batch, batch_idx: int) -> Tensor:
        return self._step(batch, "validation")

    def test_step(self, batch, batch_idx: int) -> Tensor:
        return self._step(batch, "test")

    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=self.cfg.learning_rate)

    def on_save_checkpoint(self, checkpoint: dict) -> None:
        checkpoint["emperor_pretraining_task"] = "masked-image-pretraining"
        checkpoint["emperor_pretraining_package"] = self.package_key
