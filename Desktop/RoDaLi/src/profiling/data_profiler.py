
import pandas as pd


class DataProfiler:

    """
    Analyzes datasets and generates data quality reports.
    """

    def get_basic_info(self, df):

        return {
            "rows": df.shape[0],
            "columns": df.shape[1],
            "column_names": df.columns.tolist(),
            "data_types": df.dtypes.astype(str).to_dict()
        }

    def get_missing_values(self, df):

        missing = df.isnull().sum()

        missing_percentage = (
            df.isnull().mean() * 100
        ).round(2)

        return pd.DataFrame({
            "missing_count": missing,
            "missing_percentage": missing_percentage
        })

    def get_duplicates(self, df):

        return df.duplicated().sum()

    def get_unique_values(self, df):

        return df.nunique(dropna=True)

    def get_memory_usage(self, df):

        return df.memory_usage(deep=True).sum() / 1024**2

    def profile(self, df, dataset_name):

        print("\n" + "=" * 50)
        print(f"DATA PROFILING: {dataset_name}")
        print("=" * 50)

        # Basic information
        info = self.get_basic_info(df)

        print("\n--- BASIC INFORMATION ---")
        print(f"Rows: {info['rows']}")
        print(f"Columns: {info['columns']}")
        print(f"Column names: {info['column_names']}")

        print("\nData types:")
        print(pd.Series(info["data_types"]))

        # Missing values
        print("\n--- MISSING VALUES ---")
        print(self.get_missing_values(df))

        # Duplicates
        print("\n--- DUPLICATES ---")
        print(f"Duplicate rows: {self.get_duplicates(df)}")

        # Unique values
        print("\n--- UNIQUE VALUES ---")
        print(self.get_unique_values(df))

        # Memory usage
        print("\n--- MEMORY USAGE ---")
        print(f"{self.get_memory_usage(df):.2f} MB")

        # Sample records
        print("\n--- SAMPLE RECORDS ---")
        print(df.head())
