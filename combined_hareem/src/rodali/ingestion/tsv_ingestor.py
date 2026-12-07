
from pathlib import Path
import logging

import pandas as pd

from rodali.ingestion.data_loader import DataLoader


logger = logging.getLogger(__name__)


class TSVIngestor:
    """
    Handles ingestion of TSV datasets.

    Responsibilities:
    - Load TSV data.
    - Validate column names.
    - Check expected record count.
    - Save the ingested dataset as JSON.
    """

    def __init__(
        self,
        input_path: Path,
        output_path: Path,
        expected_columns: list[str] | None = None,
        expected_records: int | None = None,
        encoding: str = "utf-8",
    ):
        self.input_path = Path(input_path)
        self.output_path = Path(output_path)
        self.expected_columns = expected_columns
        self.expected_records = expected_records
        self.encoding = encoding

        self.loader = DataLoader()

    def ingest(self) -> pd.DataFrame:
        """Run the TSV ingestion process."""

        logger.info("Starting TSV ingestion: %s", self.input_path.name)

        dataframe = self.loader.load(
            self.input_path,
            encoding=self.encoding,
            dtype="string",
        )

        self._validate_columns(dataframe)
        self._check_record_count(dataframe)
        self._save_data(dataframe)

        logger.info(
            "TSV ingestion completed. Shape: %s",
            dataframe.shape,
        )

        return dataframe

    def _validate_columns(self, dataframe: pd.DataFrame) -> None:
        """Validate column names when an expected schema is provided."""

        if self.expected_columns is None:
            return

        actual_columns = dataframe.columns.tolist()

        if actual_columns != self.expected_columns:
            raise ValueError(
                "Column mismatch.\n"
                f"Expected: {self.expected_columns}\n"
                f"Actual: {actual_columns}"
            )

    def _check_record_count(self, dataframe: pd.DataFrame) -> None:
        """Warn if the actual record count differs from expectation."""

        if self.expected_records is None:
            return

        actual_records = len(dataframe)

        if actual_records != self.expected_records:
            logger.warning(
                "Expected %s records, but found %s.",
                self.expected_records,
                actual_records,
            )

    def _save_data(self, dataframe: pd.DataFrame) -> None:
        """Save the ingested dataset as JSON."""

        self.output_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        dataframe.to_json(
            self.output_path,
            orient="records",
            indent=2,
            force_ascii=False,
        )

        logger.info("Saved TSV data to %s", self.output_path)
