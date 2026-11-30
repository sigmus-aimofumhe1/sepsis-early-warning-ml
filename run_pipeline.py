"""Run the whole pipeline: load data, build features, explore, chart, train.

Usage:
    python run_pipeline.py            # full run
    python run_pipeline.py --fast     # fewer trees, for a quick check
    python run_pipeline.py --skip-seed  # reuse an existing database
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import build_features  # noqa: E402
import explore_data  # noqa: E402
import plot_eda  # noqa: E402
import seed_db  # noqa: E402
import train_models  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--skip-seed", action="store_true", help="reuse data/sepsis_hospital.db")
    p.add_argument("--fast", action="store_true")
    p.add_argument("--resample", choices=["none", "smoteenn"], default="none")
    args = p.parse_args()

    if not args.skip_seed:
        print("\n=== Loading raw patient files into SQLite ===")
        seed_db.seed()
    print("\n=== Building SQL feature view ===")
    build_features.build_feature_view()
    print("\n=== Exploratory queries ===")
    explore_data.main()
    print("\n=== Exploratory charts ===")
    plot_eda.main()
    print("\n=== Training and evaluation ===")
    train_args = ["--resample", args.resample] + (["--fast"] if args.fast else [])
    train_models.main(train_models.parse_args(train_args))


if __name__ == "__main__":
    main()
