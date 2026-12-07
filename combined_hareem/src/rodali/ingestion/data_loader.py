
from pathlib import Path
import logging

import pandas as pd


logger = logging.getLogger(__name__)


class DataLoader:
    """
    Generic data loader supporting multiple file formats.

    Converts supported files into Pandas DataFrames.
    """

    def __init__(self):
        self.supported_formats = {
            ".csv": self._load_csv,
            ".tsv": self._load_tsv,
            ".json": self._load_json,
            ".xml": self._load_xml,
            ".xlsx": self._load_excel,
            ".xls": self._load_excel,
        }

    def load(self, file_path, **kwargs):
        """
        Load a dataset based on its file extension.

        Args:
            file_path: Path to the source file.
            **kwargs: Optional arguments passed to the reader.

        Returns:
            pd.DataFrame
        """

        path = Path(file_path)

        if not path.exists():
            raise FileNotFoundError(
                f"File not found: {path}"
            )

        if not path.is_file():
            raise ValueError(
                f"Path is not a file: {path}"
            )

        extension = path.suffix.lower()

        if extension not in self.supported_formats:
            raise ValueError(
                f"Unsupported file format: {extension}. "
                f"Supported formats: {list(self.supported_formats)}"
            )

        try:
            dataframe = self.supported_formats[extension](
                path, **kwargs
            )

            if not isinstance(dataframe, pd.DataFrame):
                raise TypeError(
                    "The loaded data is not a DataFrame."
                )

            logger.info(
                "Successfully loaded %s | Shape: %s",
                path.name,
                dataframe.shape,
            )

            return dataframe

        except Exception as error:
            raise RuntimeError(
                f"Error loading {path.name}: {error}"
            ) from error

    def _load_csv(self, path, **kwargs):
        return pd.read_csv(path, **kwargs)

    def _load_tsv(self, path, **kwargs):
        return pd.read_csv(
            path,
            sep="\t",
            **kwargs
        )

    def _load_json(self, path, **kwargs):
        return pd.read_json(path, **kwargs)

    def _load_xml(self, path, **kwargs):
        return pd.read_xml(path, **kwargs)

    def _load_excel(self, path, **kwargs):
        return pd.read_excel(path, **kwargs)
