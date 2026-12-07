
from pathlib import Path
import logging

import pandas as pd
from lxml import etree


logger = logging.getLogger(__name__)


class XMLIngestor:
    """
    Handles ingestion of the CDDB XML dataset.

    Extracts records while preserving repeated and nested XML elements.
    """

    def __init__(
        self,
        input_path: Path,
        output_path: Path,
        record_element: str = "disc",
        expected_records: int | None = None,
    ):
        self.input_path = Path(input_path)
        self.output_path = Path(output_path)
        self.record_element = record_element
        self.expected_records = expected_records

    @staticmethod
    def _get_child_values(element, tag: str) -> list[str]:
        """Get all direct child values matching a tag."""

        return [
            child.text
            for child in element.findall(tag)
            if child.text is not None
        ]

    @staticmethod
    def _get_first_value(values: list[str]) -> str | None:
        """Return the first non-empty value."""

        for value in values:
            if value.strip():
                return value

        return None

    def _extract_record(self, record) -> dict:
        """Extract fields from one CDDB XML record."""

        artist_values = self._get_child_values(record, "artist")
        title_values = self._get_child_values(record, "dtitle")
        cdextra_values = self._get_child_values(record, "cdextra")

        genre = self._get_first_value(
            self._get_child_values(record, "genre")
        )

        year = self._get_first_value(
            self._get_child_values(record, "year")
        )

        tracks = record.find("tracks")

        track_titles = []

        if tracks is not None:
            track_titles = [
                title.text
                for title in tracks.findall("title")
                if title.text is not None
            ]

        return {
            "did": self._get_first_value(
                self._get_child_values(record, "did")
            ),
            "artist": self._get_first_value(artist_values),
            "artists": artist_values,
            "dtitle": self._get_first_value(title_values),
            "dtitles": title_values,
            "genre": genre,
            "year": year,
            "cdextra": self._get_first_value(cdextra_values),
            "cdextras": cdextra_values,
            "tracks": track_titles,
        }

    def ingest(self) -> pd.DataFrame:
        """Parse, extract, validate, and save the XML dataset."""

        logger.info(
            "Starting XML ingestion: %s",
            self.input_path.name,
        )

        if not self.input_path.exists():
            raise FileNotFoundError(
                f"Input file not found: {self.input_path}"
            )

        if not self.input_path.is_file():
            raise ValueError(
                f"Input path is not a file: {self.input_path}"
            )

        try:
            tree = etree.parse(str(self.input_path))
            root = tree.getroot()

            records = [
                self._extract_record(element)
                for element in root.iter(self.record_element)
            ]

            dataframe = pd.DataFrame(records)

            self._check_record_count(dataframe)
            self._save_data(dataframe)

            logger.info(
                "XML ingestion completed. Shape: %s",
                dataframe.shape,
            )

            return dataframe

        except Exception as error:
            raise RuntimeError(
                f"Error ingesting XML file "
                f"{self.input_path.name}: {error}"
            ) from error

    def _check_record_count(self, dataframe: pd.DataFrame) -> None:
        """Warn if the actual record count differs from expectation."""

        if self.expected_records is None:
            return

        if len(dataframe) != self.expected_records:
            logger.warning(
                "Expected %s records, but found %s.",
                self.expected_records,
                len(dataframe),
            )

    def _save_data(self, dataframe: pd.DataFrame) -> None:
        """Save extracted records as JSON."""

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

        logger.info(
            "Saved XML data to %s",
            self.output_path,
        )
