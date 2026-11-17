
import pandas as pd
from pathlib import Path


class DataLoader:
    """
    Loads datasets from different file formats
    and converts them into Pandas DataFrames.
    """

    def __init__(self):
        self.supported_formats = {
            ".csv": self._load_csv,
            ".json": self._load_json,
            ".xml": self._load_xml,
            ".xlsx": self._load_excel,
            ".xls": self._load_excel
        }

    def load(self, file_path):
        """
        Load a dataset based on its file extension.

        Parameters:
            file_path (str): Path to the dataset.

        Returns:
            pd.DataFrame: Loaded dataset.
        """

        path = Path(file_path)

        # 1. Check if the file exists
        if not path.exists():
            raise FileNotFoundError(
                f"File not found: {file_path}"
            )

        # 2. Detect file format
        extension = path.suffix.lower()

        if extension not in self.supported_formats:
            raise ValueError(
                f"Unsupported file format: {extension}. "
                f"Supported formats: {list(self.supported_formats.keys())}"
            )

        # 3. Load dataset
        try:
            df = self.supported_formats[extension](path)

            # 4. Validate output
            if not isinstance(df, pd.DataFrame):
                raise TypeError("The loaded data is not a DataFrame.")

            print(f"Successfully loaded: {path.name}")
            print(f"Shape: {df.shape}")

            return df

        except Exception as e:
            raise RuntimeError(
                f"Error loading {path.name}: {e}"
            ) from e

    # -------------------------------
    # File format loading methods
    # -------------------------------

    def _load_csv(self, path):
        return pd.read_csv(path)

    def _load_json(self, path):
        return pd.read_json(path)

    def _load_xml(self, path):
        return pd.read_xml(path)

    def _load_excel(self, path):
        return pd.read_excel(path)

    # -------------------------------
    # Load two datasets
    # -------------------------------

    def load_datasets(self, path1, path2):

        df1 = self.load(path1)
        df2 = self.load(path2)

        return df1, df2
