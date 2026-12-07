
from pathlib import Path
import logging

from rodali.ingestion.data_loader import DataLoader
from rodali.ingestion.tsv_ingestor import TSVIngestor
from rodali.ingestion.xml_ingestor import XMLIngestor


logger = logging.getLogger(__name__)


class IngestionManager:
    """
    Coordinates ingestion of datasets in different file formats.

    Uses specialized ingestors for TSV and XML files.
    Uses DataLoader directly for other supported formats.
    """

    def __init__(self):
        self.data_loader = DataLoader()

    def ingest_dataset(
        self,
        input_path: Path,
        output_path: Path,
        expected_records: int | None = None,
        expected_columns: list[str] | None = None,
        encoding: str = "utf-8",
        record_element: str = "disc",
    ):
        """
        Ingest a dataset based on its file extension.

        Returns:
            pandas.DataFrame
        """

        input_path = Path(input_path)
        output_path = Path(output_path)

        extension = input_path.suffix.lower()

        logger.info("Ingesting dataset: %s", input_path.name)

        if extension == ".tsv":
            ingestor = TSVIngestor(
                input_path=input_path,
                output_path=output_path,
                expected_columns=expected_columns,
                expected_records=expected_records,
                encoding=encoding,
            )

            return ingestor.ingest()

        elif extension == ".xml":
            ingestor = XMLIngestor(
                input_path=input_path,
                output_path=output_path,
                record_element=record_element,
                expected_records=expected_records,
            )

            return ingestor.ingest()

        else:
            # Generic loading for CSV, JSON, Excel, etc.
            dataframe = self.data_loader.load(
                input_path,
                encoding=encoding,
                dtype="string",
            )

            if (
                expected_columns is not None
                and dataframe.columns.tolist() != expected_columns
            ):
                raise ValueError(
                    "Column mismatch.\n"
                    f"Expected: {expected_columns}\n"
                    f"Actual: {dataframe.columns.tolist()}"
                )

            if (
                expected_records is not None
                and len(dataframe) != expected_records
            ):
                logger.warning(
                    "Expected %s records, but found %s.",
                    expected_records,
                    len(dataframe),
                )

            output_path.parent.mkdir(
                parents=True,
                exist_ok=True,
            )

            dataframe.to_json(
                output_path,
                orient="records",
                indent=2,
                force_ascii=False,
            )

            logger.info("Saved dataset to %s", output_path)

            return dataframe
