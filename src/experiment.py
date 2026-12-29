"""Prepare and run the fixed-beta comparisons from the repository root."""

import argparse
from pathlib import Path

from experiments import EXPECTED_DATA

from . import jl_benchmark as benchmark
from .jl_data import SUBSET_SEED, N, verify_benchmark_data
from .jl_reproduce import run_selected

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"


def prepare(name):
    """Fetch missing inputs and verify the exact sample and preprocessing."""
    cfg = benchmark.Config(subset_seed=SUBSET_SEED)
    benchmark.load_database(name, N[name], cfg, DATA_DIR)
    return verify_benchmark_data(DATA_DIR, (name,))


def run(name):
    """Train or resume the nine matched runs for one dataset."""
    prepare(name)
    return run_selected(DATA_DIR, RESULTS_DIR / name, datasets=(name,), expected_data=EXPECTED_DATA)


def main(datasets):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--prepare-only", action="store_true", help="Verify inputs and exit before training."
    )
    args = parser.parse_args()
    for name in datasets:
        if args.prepare_only:
            print(prepare(name).to_string(index=False))
        else:
            _, _, summary = run(name)
            print(summary.to_string(index=False))
