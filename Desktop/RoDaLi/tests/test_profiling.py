
print("TEST PROFILING FILE IS RUNNING!")

from src.ingestion.data_loader import DataLoader
from src.profiling.data_profiler import DataProfiler
from src.config import DATASET_1_PATH, DATASET_2_PATH


def main():

    print("\nStarting Data Profiling Test...")

    # Step 1: Load datasets
    loader = DataLoader()

    print("\nLoading datasets...")

    df1, df2 = loader.load_datasets(
        DATASET_1_PATH,
        DATASET_2_PATH
    )

    print("\nBoth datasets loaded!")

    # Step 2: Create profiler
    profiler = DataProfiler()

    # Step 3: Profile Dataset 1
    print("\nProfiling Dataset 1...")
    profiler.profile(df1, "Dataset 1")

    # Step 4: Profile Dataset 2
    print("\nProfiling Dataset 2...")
    profiler.profile(df2, "Dataset 2")

    print("\nData Profiling Test Completed!")


if __name__ == "__main__":
    main()
