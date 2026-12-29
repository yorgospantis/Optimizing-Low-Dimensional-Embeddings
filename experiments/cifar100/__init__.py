"""CIFAR-100 benchmark configuration (flattened pixels / 255)."""

NAME = "cifar100"
TITLE = "CIFAR-100"
BETA = 7.5
# Expected input dimensions and fingerprint after preprocessing.
INPUT = {
    "n": 2048,
    "d": 3072,
    "data_sha256": "b7fec510392259eb10bdae00c102e960753f70ab99f784ad4dd5df3b29899d7e",
    "k": 64,
    "rank": 2047,
    "nonzero_pairs": 2096128,
}
