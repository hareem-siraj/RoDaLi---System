
import pandas as pd

from src.preprocessing.text_cleaner import clean


class Preprocessor:

    """
    Generic preprocessing class for record linkage.
    Preserves original data and creates normalized columns.
    """

    def __init__(self, text_columns=None):

        # Columns to normalize are provided by the user.
        # None means no explicit selection has been made.
        self.text_columns = text_columns

    def standardize_column_names(self, df):

        df = df.copy()

        df.columns = (
            df.columns
            .astype(str)
            .str.strip()
            .str.lower()
            .str.replace(r"\s+", "_", regex=True)
        )

        return df

    def normalize_text_columns(self, df):

        df = df.copy()

        # If no columns were specified, automatically
        # identify columns containing text values.
        if self.text_columns is None:

            columns_to_normalize = df.select_dtypes(
                include=["object", "string"]
            ).columns.tolist()

        else:

            columns_to_normalize = self.text_columns

        for column in columns_to_normalize:

            if column not in df.columns:
                continue

            normalized_column = column + "_normalized"

            df[normalized_column] = clean(
                df[column],
                lowercase=True,
                strip_accents=None,
                remove_brackets=False
            )

        return df

    def get_missing_values(self, df):

        return pd.DataFrame({
            "missing_count": df.isnull().sum(),
            "missing_percentage": (
                df.isnull().mean() * 100
            ).round(2)
        })

    def get_duplicates(self, df):

        return df.duplicated().sum()

    def preprocess(self, df, dataset_name):

        print("\n" + "=" * 50)
        print(f"PREPROCESSING: {dataset_name}")
        print("=" * 50)

        df = self.standardize_column_names(df)

        df = self.normalize_text_columns(df)

        print("\n--- MISSING VALUES ---")
        print(self.get_missing_values(df))

        print("\n--- DUPLICATES ---")
        print(self.get_duplicates(df))

        print("\n--- PREPROCESSING COMPLETED ---")

        return df
