from pathlib import Path

# Project root directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Data directories
DATA_DIR = PROJECT_ROOT / "dataset"

RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
GROUND_TRUTH_DIR = DATA_DIR / "ground_truth"
RESULTS_DIR = DATA_DIR / "results"

# Input datasets
DATASET_1_PATH = RAW_DATA_DIR / "cddb_500_dirty_100percent_cd_dataset2.xml"
DATASET_2_PATH = RAW_DATA_DIR / "cddb_ID_nested_10000.xml"