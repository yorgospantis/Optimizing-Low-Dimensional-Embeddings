"""MNIST benchmark configuration (flattened pixels / 255)."""

NAME = "mnist"
TITLE = "MNIST"
BETA = 3.0
# Expected input dimensions and fingerprint after preprocessing.
INPUT = {
    "n": 2048,
    "d": 784,
    "data_sha256": "65af1210a8c3015377ba6be1d7e85a741bf45de1bb0789f9ec66d6482dbf581c",
    "k": 64,
    "rank": 784,
    "nonzero_pairs": 2096128,
}
