print("TEST FILE IS RUNNING!")
from src.ingestion.data_loader import DataLoader

from src.config import DATASET_1_PATH, DATASET_2_PATH


def main():
    print("Starting DataLoader test...")
    print("Dataset 1 path:", DATASET_1_PATH)
    print("Dataset 1 exists:", DATASET_1_PATH.exists())

    print("Dataset 2 path:", DATASET_2_PATH)
    print("Dataset 2 exists:", DATASET_2_PATH.exists())
    # Create DataLoader instance
    loader = DataLoader()

    # Load datasets using paths from config.py
    df1, df2 = loader.load_datasets(
        DATASET_1_PATH,
        DATASET_2_PATH
    )

    # Display Dataset 1 information
    print("\n========== DATASET 1 ==========")
    print(df1.head())
    df1.info()

    # Display Dataset 2 information
    print("\n========== DATASET 2 ==========")
    print(df2.head())
    df2.info()


if __name__ == "__main__":
    main()