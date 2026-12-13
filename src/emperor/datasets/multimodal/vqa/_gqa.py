import json
from typing import TypedDict

from emperor.datasets.multimodal.vqa._adapter import QuestionAdapter, QuestionSplit


class _Question(TypedDict):
    imageId: str
    question: str
    answer: str


class GQA(QuestionAdapter):
    num_classes: int = 1852  # approximate number of unique GQA answers
    vocab_size: int = 3097  # approximate GQA question vocab size

    def __init__(
        self,
        batch_size: int = 64,
        question_length: int = 20,
        resize: tuple[int, int] = (224, 224),
        train_questions_file: str = "data/gqa/train_balanced_questions.json",
        val_questions_file: str = "data/gqa/val_balanced_questions.json",
        image_root: str = "data/gqa/images",
        num_answer_classes: int = 1852,
    ) -> None:
        super().__init__(batch_size, question_length, resize, num_answer_classes)
        self.train_questions_file = train_questions_file
        self.val_questions_file = val_questions_file
        self.image_root = image_root

    def _read_split(self, train: bool) -> QuestionSplit:
        path = self.train_questions_file if train else self.val_questions_file
        with open(path, encoding="utf-8") as file:
            questions: dict[str, _Question] = json.load(file)
        return QuestionSplit(
            self.image_root,
            (item["question"] for item in questions.values()),
            (item["answer"] for item in questions.values()),
            (
                (f"{item['imageId']}.jpg", item["question"], item["answer"])
                for item in questions.values()
            ),
        )
