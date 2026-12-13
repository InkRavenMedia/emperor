import json
from typing import Literal, TypedDict, overload

from emperor.datasets.multimodal.vqa._adapter import QuestionAdapter, QuestionSplit

_TRAIN_IMAGE_PREFIX = "COCO_train2014"
_VALIDATION_IMAGE_PREFIX = "COCO_val2014"


class _Question(TypedDict):
    question_id: int
    question: str
    image_id: int


class _Annotation(TypedDict):
    question_id: int
    multiple_choice_answer: str


class VQAv2(QuestionAdapter):
    num_classes: int = 3129  # standard top-3129 VQA answer classes
    vocab_size: int = 19901  # approximate VQA v2 question vocab size

    def __init__(
        self,
        batch_size: int = 64,
        question_length: int = 20,
        resize: tuple[int, int] = (224, 224),
        train_questions_file: str = "data/vqa_v2/v2_Questions_Train_mscoco.json",
        train_annotations_file: str = "data/vqa_v2/v2_Annotations_Train_mscoco.json",
        val_questions_file: str = "data/vqa_v2/v2_Questions_Val_mscoco.json",
        val_annotations_file: str = "data/vqa_v2/v2_Annotations_Val_mscoco.json",
        train_image_root: str = "data/coco/train2014",
        val_image_root: str = "data/coco/val2014",
        num_answer_classes: int = 3129,
    ) -> None:
        super().__init__(batch_size, question_length, resize, num_answer_classes)
        self.train_questions_file = train_questions_file
        self.train_annotations_file = train_annotations_file
        self.val_questions_file = val_questions_file
        self.val_annotations_file = val_annotations_file
        self.train_image_root = train_image_root
        self.val_image_root = val_image_root

    def _read_split(self, train: bool) -> QuestionSplit:
        questions = self._load_json(
            self.train_questions_file if train else self.val_questions_file, "questions"
        )
        annotations = self._load_json(
            self.train_annotations_file if train else self.val_annotations_file,
            "annotations",
        )
        prefix = _TRAIN_IMAGE_PREFIX if train else _VALIDATION_IMAGE_PREFIX
        rows = (
            (
                f"{prefix}_{question['image_id']:012d}.jpg",
                question["question"],
                annotations[identifier]["multiple_choice_answer"],
            )
            for identifier, question in questions.items()
            if identifier in annotations
        )
        return QuestionSplit(
            self.train_image_root if train else self.val_image_root,
            (question["question"] for question in questions.values()),
            (answer["multiple_choice_answer"] for answer in annotations.values()),
            rows,
        )

    @overload
    def _load_json(
        self, path: str, collection: Literal["questions"]
    ) -> dict[int, _Question]:
        """Read image IDs and question text by question ID."""

    @overload
    def _load_json(
        self, path: str, collection: Literal["annotations"]
    ) -> dict[int, _Annotation]:
        """Read the multiple-choice answers by question ID."""

    def _load_json(
        self, path: str, collection: str
    ) -> dict[int, _Question] | dict[int, _Annotation]:
        with open(path, encoding="utf-8") as file:
            data = json.load(file)
        if collection in data:
            return {row["question_id"]: row for row in data[collection]}
        return data
