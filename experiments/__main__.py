"""Run the five fixed-beta experiments."""

from src.experiment import main

from . import DATASETS

if __name__ == "__main__":
    main(DATASETS)
