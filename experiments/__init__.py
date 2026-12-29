"""Dataset configurations for the fixed-beta experiments."""

from . import cifar10, cifar100, digits, fashion_mnist, mnist

# The image dataset index is part of the sampling seed. Preserve this order.
CONFIGS = (mnist, fashion_mnist, cifar10, cifar100, digits)
DATASETS = tuple(cfg.NAME for cfg in CONFIGS)
NAMES = {cfg.NAME: cfg.TITLE for cfg in CONFIGS}
EXPECTED_DATA = {cfg.NAME: cfg.INPUT for cfg in CONFIGS}
BEST_BETAS = {cfg.NAME: cfg.BETA for cfg in CONFIGS}
