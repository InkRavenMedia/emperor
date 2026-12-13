from importlib import import_module

from emperor.datasets.image._transforms import ImageTransform
from emperor.datasets.image.captioning._adapter import CaptionAdapter, CaptionSource


class Flickr30k(CaptionAdapter):
    vocab_size: int = 18857  # approximate Flickr30k vocab size
    num_classes: int = vocab_size

    def __init__(
        self,
        batch_size: int = 64,
        sequence_length: int = 64,
        resize: tuple[int, int] = (224, 224),
        root: str = "data/flickr30k",
        train_ann_file: str = "data/flickr30k/captions_train.token",
        val_ann_file: str = "data/flickr30k/captions_val.token",
    ) -> None:
        super().__init__(
            batch_size, sequence_length, resize, train_ann_file, val_ann_file, root
        )

    def _source(self, train: bool, transform: ImageTransform) -> CaptionSource:
        return import_module("torchvision.datasets").Flickr30k(
            root=self.root,
            ann_file=self.train_ann_file if train else self.val_ann_file,
            transform=transform,
        )
