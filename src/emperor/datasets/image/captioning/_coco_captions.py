from importlib import import_module

from emperor.datasets.image._transforms import ImageTransform
from emperor.datasets.image.captioning._adapter import CaptionAdapter, CaptionSource


class CocoCaptions(CaptionAdapter):
    vocab_size: int = 10000
    num_classes: int = vocab_size

    def __init__(
        self,
        batch_size: int = 64,
        sequence_length: int = 64,
        resize: tuple[int, int] = (224, 224),
        train_ann_file: str = "data/coco/annotations/captions_train2017.json",
        val_ann_file: str = "data/coco/annotations/captions_val2017.json",
        train_root: str = "data/coco/train2017",
        val_root: str = "data/coco/val2017",
    ) -> None:
        super().__init__(
            batch_size, sequence_length, resize, train_ann_file, val_ann_file
        )
        self.train_root = train_root
        self.val_root = val_root

    def _source(self, train: bool, transform: ImageTransform) -> CaptionSource:
        return import_module("torchvision.datasets").CocoCaptions(
            root=self.train_root if train else self.val_root,
            annFile=self.train_ann_file if train else self.val_ann_file,
            transform=transform,
        )
