
from src.ingestion.data_loader import DataLoader
from src.preprocessing.preprocessor import Preprocessor
from src.config import (
    DATASET_1_PATH,
    DATASET_2_PATH,
    PROCESSED_DATA_DIR
)


def main():

    print("\nSTARTING CDDB PREPROCESSING TEST")

    # ---------------------------------
    # 1. Load the original datasets
    # ---------------------------------

    loader = DataLoader()

    df1, df2 = loader.load_datasets(
        DATASET_1_PATH,
        DATASET_2_PATH
    )

    print("\nOriginal Dataset 1 columns:")
    print(df1.columns.tolist())

    print("\nOriginal Dataset 2 columns:")
    print(df2.columns.tolist())

    # ---------------------------------
    # 2. Initialize generic Preprocessor
    # ---------------------------------

    preprocessor = Preprocessor()

    # ---------------------------------
    # 3. Preprocess both datasets
    # ---------------------------------

    processed_df1 = preprocessor.preprocess(
        df1,
        "CDDB Dataset 1"
    )

    processed_df2 = preprocessor.preprocess(
        df2,
        "CDDB Dataset 2"
    )

    # ---------------------------------
    # 4. Display processed datasets
    # ---------------------------------

    print("\n========== PROCESSED DATASET 1 ==========")
    print(processed_df1.head().to_string())

    print("\n========== PROCESSED DATASET 2 ==========")
    print(processed_df2.head().to_string())

    # ---------------------------------
    # 5. Display normalized columns
    # ---------------------------------

    print("\nNormalized columns in Dataset 1:")
    print([
        col for col in processed_df1.columns
        if col.endswith("_normalized")
    ])

    print("\nNormalized columns in Dataset 2:")
    print([
        col for col in processed_df2.columns
        if col.endswith("_normalized")
    ])

    # ---------------------------------
    # 6. Save processed datasets
    # ---------------------------------

    PROCESSED_DATA_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    processed_df1.to_pickle(
        PROCESSED_DATA_DIR / "dataset_1.pkl"
    )

    processed_df2.to_pickle(
        PROCESSED_DATA_DIR / "dataset_2.pkl"
    )

    print("\nProcessed datasets saved successfully!")

    print("\nCDDB PREPROCESSING TEST COMPLETED!")


if __name__ == "__main__":
    main()
