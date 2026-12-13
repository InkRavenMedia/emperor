from importlib import import_module

from emperor.datasets.image._transforms import ImageTransform
from emperor.datasets.image.captioning._adapter import CaptionAdapter, CaptionSource


class Flickr8k(CaptionAdapter):
    """Use the Flickr8k HTML caption tables expected by torchvision."""

    vocab_size: int = 8918  # approximate Flickr8k vocab size
    num_classes: int = vocab_size

    def __init__(
        self,
        batch_size: int = 64,
        sequence_length: int = 64,
        resize: tuple[int, int] = (224, 224),
        root: str = "data/flickr8k",
        train_ann_file: str = "data/flickr8k/captions_train.html",
        val_ann_file: str = "data/flickr8k/captions_val.html",
    ) -> None:
        super().__init__(
            batch_size, sequence_length, resize, train_ann_file, val_ann_file, root
        )

    def _source(self, train: bool, transform: ImageTransform) -> CaptionSource:
        return import_module("torchvision.datasets").Flickr8k(
            root=self.root,
            ann_file=self.train_ann_file if train else self.val_ann_file,
            transform=transform,
        )
