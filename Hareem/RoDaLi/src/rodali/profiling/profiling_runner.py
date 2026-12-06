
import argparse
import json
import logging

from rodali.profiling.dataset1_profiling import profile_dataset1
from rodali.profiling.dataset2_profiling import profile_dataset2


def setup_logging():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )


def main():
    parser = argparse.ArgumentParser(
        description="RoDaLi data profiling"
    )

    parser.add_argument(
        "--dataset",
        choices=["dataset1", "dataset2", "all"],
        default="all",
    )

    args = parser.parse_args()

    setup_logging()
    logger = logging.getLogger(__name__)

    if args.dataset in ("dataset1", "all"):
        report1 = profile_dataset1()

        print("\nDATASET 1 PROFILE")
        print(json.dumps(report1, indent=4, ensure_ascii=False))

    if args.dataset in ("dataset2", "all"):
        report2 = profile_dataset2()

        print("\nDATASET 2 PROFILE")
        print(json.dumps(report2, indent=4, ensure_ascii=False))

    logger.info("Profiling process completed.")


if __name__ == "__main__":
    main()
