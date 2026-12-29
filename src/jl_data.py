"""Portable dataset import/download helpers for the frozen JL benchmark.

No network operation occurs at import or during verify_benchmark_data().
The image benchmark uses the original 2,048-point test subsets, not the full
training sets. Full training and test splits can be downloaded separately.
"""

import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from experiments import DATASETS, EXPECTED_DATA, NAMES

IMAGE_DATASETS = DATASETS[:4]
N = {name: info["n"] for name, info in EXPECTED_DATA.items()}
D = {name: info["d"] for name, info in EXPECTED_DATA.items()}
K = {name: info["k"] for name, info in EXPECTED_DATA.items()}
FULL_TRAIN = dict(mnist=60000, fashion_mnist=60000, cifar10=50000, cifar100=50000)
FULL_TEST = {name: 10000 for name in IMAGE_DATASETS}
SUBSET_SEED = 20261211
SOURCES = {
    "mnist": "https://github.com/cvdfoundation/mnist",
    "fashion_mnist": "https://github.com/zalandoresearch/fashion-mnist",
    "cifar10": "https://www.cs.toronto.edu/~kriz/cifar.html",
    "cifar100": "https://www.cs.toronto.edu/~kriz/cifar.html",
    "digits": "https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html",
}
EXPECTED_SUBSET_SHA256 = {
    "mnist": "34bb2809ed9ad1facf0f4ef897acf8a7443449a4aa5519f8db0c31cd0e20354d",
    "fashion_mnist": "7b14e3343c08e1d2183e2e775a39a547500bc47d15d5126ad549a631b4abb0b4",
    "cifar10": "d1fb34dd3d9bdfbfacba4fa5251b27bd7dbd9e6ff262aab441ad643b544fa2a5",
    "cifar100": "d766978cae8dcd22fc35faa8e041ad64483882ff26ded21b43aff77c12379f3e",
}


def sha_array(array):
    """Use exactly the checksum convention of the original experiment."""
    array = np.ascontiguousarray(array)
    h = hashlib.sha256()
    h.update(str(array.shape).encode())
    h.update(str(array.dtype).encode())
    h.update(array.tobytes())
    return h.hexdigest()


def source_table():
    """Dataset sources, full populations, and the actual benchmark dimensions."""
    return pd.DataFrame(
        [
            {
                "dataset": NAMES[name],
                "original_dimension_d": D[name],
                "embedding_dimension_k": K[name],
                "benchmark_points_n": N[name],
                "benchmark_split": "selected test points"
                if name in IMAGE_DATASETS
                else "all points",
                "full_train_points": FULL_TRAIN.get(name, None),
                "full_test_points": FULL_TEST.get(name, None),
                "full_total_points": FULL_TRAIN[name] + FULL_TEST[name]
                if name in IMAGE_DATASETS
                else N[name],
                "source": SOURCES[name],
            }
            for name in DATASETS
        ]
    )


def _check_subset(name, path):
    x = np.load(path, allow_pickle=False)
    expected_shape = (2048, 28, 28) if name in ("mnist", "fashion_mnist") else (2048, 32, 32, 3)
    if x.dtype != np.uint8 or x.shape != expected_shape:
        raise ValueError(
            f"Invalid {name} subset: {x.shape}, {x.dtype}; expected {expected_shape}, uint8"
        )
    actual = sha_array(x)
    if actual != EXPECTED_SUBSET_SHA256[name]:
        raise ValueError(f"{name} does not match the frozen benchmark subset: {actual}")
    return x, actual


def verify_benchmark_data(data_dir, datasets=DATASETS):
    """Check selected inputs offline, including sampling seeds and preprocessing."""
    from . import jl_benchmark as benchmark

    data_dir = Path(data_dir)
    datasets = tuple(datasets)
    for name in datasets:
        if name not in IMAGE_DATASETS:
            continue
        path = data_dir / f"{name}_subset2048_uint8.npy"
        if not path.is_file():
            raise FileNotFoundError(
                f"Missing {path}. Run python -m experiments.{name} --prepare-only first."
            )
        _, actual = _check_subset(name, path)
        meta_path = path.with_suffix(".json")
        if not meta_path.is_file():
            raise FileNotFoundError(f"Missing subset provenance: {meta_path}")
        meta = json.loads(meta_path.read_text())
        if meta.get("array_sha256") != actual:
            raise ValueError(f"Hash metadata does not match {path}")
        if meta.get("seed") != [SUBSET_SEED, IMAGE_DATASETS.index(name)]:
            raise ValueError(f"Unexpected subset sampling seed for {name}")
    rows = []
    cfg = benchmark.Config(subset_seed=SUBSET_SEED)
    for name in datasets:
        X, info = benchmark.load_database(name, N[name], cfg, data_dir)
        if X.shape != (N[name], D[name]) or not np.isfinite(X).all():
            raise ValueError(f"Unexpected preprocessed {name} matrix: {X.shape}")
        if info["data_sha256"] != EXPECTED_DATA[name]["data_sha256"]:
            raise ValueError(f"Preprocessed {name} differs from the original experiment")
        rows.append(
            {
                "dataset": NAMES[name],
                "n": X.shape[0],
                "d": X.shape[1],
                "k": K[name],
                "preprocessing": info["preprocessing"],
                "data_sha256": info["data_sha256"],
                "status": "verified",
            }
        )
    return pd.DataFrame(rows)


def import_benchmark_cache(source_dir, data_dir):
    """Import the four exact .npy/.json pairs from another benchmark cache.

    Pass the directory containing mnist_subset2048_uint8.npy, etc. Files with
    different pixel data are rejected; an existing different cache is not replaced.
    """
    source_dir, data_dir = Path(source_dir), Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    for name in IMAGE_DATASETS:
        src = source_dir / f"{name}_subset2048_uint8.npy"
        _, actual = _check_subset(name, src)
        meta_src = src.with_suffix(".json")
        metadata = json.loads(meta_src.read_text())
        if metadata.get("array_sha256") != actual:
            raise ValueError(f"Source metadata differs from pixel hash: {meta_src}")
        for path in (src, meta_src):
            target = data_dir / path.name
            if target.resolve() == path.resolve():
                continue
            if target.exists():
                if path.suffix == ".npy":
                    _check_subset(name, target)
                elif json.loads(target.read_text()).get("array_sha256") != actual:
                    raise ValueError(f"Refusing to overwrite different cache metadata: {target}")
                continue
            temporary = target.with_name(target.name + ".tmp")
            shutil.copyfile(path, temporary)
            temporary.replace(target)
    return verify_benchmark_data(data_dir)


def _torchvision_classes():
    # Import torchvision only when fetching or processing image archives.
    try:
        from torchvision import datasets
    except Exception as exc:
        raise RuntimeError(
            "Install compatible torch/torchvision versions from requirements.txt to download full image datasets."
        ) from exc
    return dict(
        mnist=datasets.MNIST,
        fashion_mnist=datasets.FashionMNIST,
        cifar10=datasets.CIFAR10,
        cifar100=datasets.CIFAR100,
    )


def download_full_image_datasets(full_data_dir, download=True):
    """Download/load both complete train and test splits for each image dataset.

    torchvision checks its published archive/file MD5s. To import an already
    populated torchvision-compatible directory, set download=False. Digits ships with scikit-learn.
    """
    full_data_dir = Path(full_data_dir)
    full_data_dir.mkdir(parents=True, exist_ok=True)
    classes = _torchvision_classes()
    rows = []
    for name in IMAGE_DATASETS:
        for train in (True, False):
            ds = classes[name](root=str(full_data_dir), train=train, download=download)
            expected = FULL_TRAIN[name] if train else FULL_TEST[name]
            if len(ds) != expected:
                raise ValueError(f"Unexpected population for {name}, train={train}: {len(ds)}")
            rows.append(
                {
                    "dataset": NAMES[name],
                    "split": "train" if train else "test",
                    "points": len(ds),
                    "d": D[name],
                    "source": SOURCES[name],
                }
            )
            del ds
    return pd.DataFrame(rows)


def prepare_subsets_from_torchvision(full_data_dir, data_dir, download=False):
    """Recreate exactly the original benchmark subsets from full test splits.

    The seed, sample order, NHW/NHWC layout, and SHA256 must all match the original
    benchmark. This never changes the benchmark to use full training populations.
    download=True may fetch test data; use download_full_image_datasets() first
    when complete training and test archives are wanted.
    """
    full_data_dir, data_dir = Path(full_data_dir), Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    classes = _torchvision_classes()
    for index, name in enumerate(IMAGE_DATASETS):
        ds = classes[name](root=str(full_data_dir), train=False, download=download)
        images = ds.data.numpy() if hasattr(ds.data, "numpy") else np.asarray(ds.data)
        if len(images) != FULL_TEST[name]:
            raise ValueError(f"Unexpected {name} test population: {len(images)}")
        seed = [SUBSET_SEED, index]
        indices = np.random.default_rng(np.random.SeedSequence(seed)).choice(
            len(images), N[name], replace=False
        )
        subset = np.ascontiguousarray(images[indices], dtype=np.uint8)
        checksum = sha_array(subset)
        if checksum != EXPECTED_SUBSET_SHA256[name]:
            raise ValueError(
                f"{name} test ordering/pixels differ from the frozen benchmark. Got {checksum}."
            )
        path = data_dir / f"{name}_subset2048_uint8.npy"
        if path.exists():
            _check_subset(name, path)
        else:
            temporary = path.with_suffix(".tmp.npy")
            np.save(temporary, subset, allow_pickle=False)
            temporary.replace(path)
        meta_path = path.with_suffix(".json")
        if not meta_path.exists():
            metadata = {
                "source": "torchvision official test split",
                "source_url": SOURCES[name],
                "split": "test",
                "population_rows": len(images),
                "seed": seed,
                "indices": indices.tolist(),
                "array_sha256": checksum,
                "shape": list(subset.shape),
                "layout": "NHW" if index < 2 else "NHWC",
            }
            temporary = meta_path.with_suffix(".json.tmp")
            temporary.write_text(json.dumps(metadata, indent=2) + "\n")
            temporary.replace(meta_path)
        del ds, images, subset
    return verify_benchmark_data(data_dir)
