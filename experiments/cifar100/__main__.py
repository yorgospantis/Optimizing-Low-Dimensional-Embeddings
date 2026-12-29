"""Run all three objectives on CIFAR-100."""

from src.experiment import main

from . import NAME

if __name__ == "__main__":
    main((NAME,))
