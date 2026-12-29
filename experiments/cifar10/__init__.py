"""CIFAR-10 benchmark configuration (flattened pixels / 255)."""

NAME = "cifar10"
TITLE = "CIFAR-10"
BETA = 3.0
# Expected input dimensions and fingerprint after preprocessing.
INPUT = {
    "n": 2048,
    "d": 3072,
    "data_sha256": "01a457f4581da6ac655bd3c1761a208bae53cbec219873242f36c086413a4f60",
    "k": 64,
    "rank": 2047,
    "nonzero_pairs": 2096128,
}
