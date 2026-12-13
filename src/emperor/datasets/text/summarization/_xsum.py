from emperor.datasets.text._rows import RowProvider
from emperor.datasets.text.summarization._adapter import (
    SummarizationAdapter,
    SummaryRow,
)


class XSum(SummarizationAdapter):
    document_length: int = 512
    summary_length: int = 64

    def __init__(
        self,
        batch_size: int = 16,
        document_length: int = 512,
        summary_length: int = 64,
    ) -> None:
        super().__init__(
            batch_size, RowProvider("xsum"), document_length, summary_length
        )
        self.document_length = document_length

    @staticmethod
    def _texts(row: SummaryRow) -> tuple[str, str]:
        return row["document"], row["summary"]
