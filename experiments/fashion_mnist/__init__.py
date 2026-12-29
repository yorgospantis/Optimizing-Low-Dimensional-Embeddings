"""Fashion-MNIST benchmark configuration (flattened pixels / 255)."""

NAME = "fashion_mnist"
TITLE = "Fashion-MNIST"
BETA = 5.0
# Expected input dimensions and fingerprint after preprocessing.
INPUT = {
    "n": 2048,
    "d": 784,
    "data_sha256": "14024a1138921ac819c4f523c677fe78671dfd8317afa9d16f2982b1d1a73132",
    "k": 64,
    "rank": 784,
    "nonzero_pairs": 2096128,
}
