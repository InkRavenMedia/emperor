from emperor.datasets.text._rows import RowProvider
from emperor.datasets.text.summarization._adapter import (
    SummarizationAdapter,
    SummaryRow,
)


class CnnDailyMail(SummarizationAdapter):
    article_length: int = 512
    summary_length: int = 128

    def __init__(
        self,
        batch_size: int = 16,
        article_length: int = 512,
        summary_length: int = 128,
        version: str = "3.0.0",
    ) -> None:
        super().__init__(
            batch_size,
            RowProvider("cnn_dailymail", version),
            article_length,
            summary_length,
        )
        self.article_length = article_length
        self.version = version

    @staticmethod
    def _texts(row: SummaryRow) -> tuple[str, str]:
        return row["article"], row["highlights"]
