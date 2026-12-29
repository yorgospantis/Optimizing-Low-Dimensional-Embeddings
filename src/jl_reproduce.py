"""Run selected fixed-beta and naive controls with the printed Tsikouras proxy.

This isolated wrapper calls the benchmark with the literal-proxy variance penalty. A completed cache is
reused only inside a directory identified by data, configuration, source code,
and numeric-library versions. Full optimizer reruns use 1,000 updates; this
module never launches the original 60-value beta search.
"""

import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn
import torch
from threadpoolctl import threadpool_limits

from experiments import BEST_BETAS
from experiments import DATASETS as ALL_DATASETS

from . import jl_benchmark as benchmark

SEEDS = (40, 41, 42)
SETTINGS = {name: (n, k) for name, n, k in benchmark.SETTINGS}
METRICS = ["D_raw", "D_balanced", "q_min", "q_max"]


def _hash_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def summarize_endpoints(endpoints, datasets=ALL_DATASETS, best_betas=None):
    """Mean and sample SD over seeds at the final update, never best checkpoint."""
    betas = BEST_BETAS if best_betas is None else best_betas
    rows = []
    for name in datasets:
        part = endpoints[endpoints.dataset.eq(name)]
        groups = {method: part[part.method.eq(method)] for method in benchmark.METHODS}
        seed_sets = [set(frame.seed.astype(int)) for frame in groups.values()]
        if any(not seeds for seeds in seed_sets) or any(
            seeds != seed_sets[0] for seeds in seed_sets
        ):
            raise ValueError(f"Missing or unmatched method seeds for {name}")
        for method, frame in groups.items():
            if frame.seed.duplicated().any() or not frame.step.eq(1000).all():
                raise ValueError(f"Expected exactly one final endpoint per seed: {name}/{method}")
        ours = groups["squared_softmax"]
        row = dict(
            dataset=name,
            n=int(ours.n.iloc[0]),
            k=int(ours.k.iloc[0]),
            absolute_beta=float(betas[name]),
            runs=len(ours),
            step=1000,
            D_balanced_mean=float(ours.D_balanced.mean()),
            D_balanced_std=float(ours.D_balanced.std(ddof=1)),
        )
        for method in ("naive", "tsikouras"):
            row[f"{method}_mean"] = float(groups[method].D_balanced.mean())
            row[f"{method}_std"] = float(groups[method].D_balanced.std(ddof=1))
        rows.append(row)
    return pd.DataFrame(rows)


def _validate_frame(frame, name, method, seed, beta, initial):
    if frame.step.tolist() != list(range(0, 1001, 25)):
        raise ValueError(f"Incomplete checkpoint history: {name}/{method}/{seed}")
    if set(frame.dataset) != {name} or set(frame.method) != {method} or set(frame.seed) != {seed}:
        raise ValueError("Run identity does not match the request")
    if not np.isfinite(frame[METRICS].to_numpy(float)).all():
        raise ValueError("Nonfinite distortion metric")
    if not np.isfinite(frame.loc[frame.step.gt(0), "train_loss"]).all():
        raise ValueError("Nonfinite training loss")
    if not np.allclose(frame.iloc[0][METRICS].to_numpy(float), initial, rtol=1e-8, atol=1e-8):
        raise ValueError("Methods must start from the same original-coordinate Gaussian map")
    if method == "squared_softmax":
        if not np.allclose(frame.loc[frame.step.gt(0), "beta"], beta, rtol=1e-12, atol=1e-12):
            raise ValueError("Expected the selected fixed absolute beta at every update")
    elif not frame.beta.isna().all():
        raise ValueError("Baseline objectives do not use beta")


def run_selected(
    data_dir,
    output_dir,
    datasets=ALL_DATASETS,
    best_betas=None,
    seeds=SEEDS,
    device="cpu",
    cpu_threads=4,
    expected_data=None,
):
    """Train selected fixed beta, naive, and the printed proxy, with exact metrics.

    Parameters
    ----------
    data_dir : path
        Local input cache, prepared by the dataset runner. Missing image caches
        raise an error instead of silently downloading or sampling other points.
    output_dir : path
        Directory for training outputs and reusable runs.
    expected_data : dict, optional
        Original metadata keyed by dataset with d,n,k,data_sha256. Passing it
        verifies the precise preprocessed points used in the original runs.

    Returns checkpoints, endpoints, summary as three pandas DataFrames.
    """
    data_dir, output_dir = Path(data_dir), Path(output_dir)
    datasets = tuple(datasets)
    seeds = tuple(int(seed) for seed in seeds)
    betas = dict(BEST_BETAS if best_betas is None else best_betas)
    if (
        not datasets
        or len(set(datasets)) != len(datasets)
        or not set(datasets) <= set(ALL_DATASETS)
    ):
        raise ValueError("Choose distinct supported datasets")
    if len(seeds) < 2 or len(set(seeds)) != len(seeds):
        raise ValueError("Use at least two distinct seeds to report sample SD")
    if any(not np.isfinite(betas[name]) or betas[name] <= 0 for name in datasets):
        raise ValueError("Each dataset needs one positive finite beta")
    if cpu_threads < 1:
        raise ValueError("cpu_threads must be positive")
    cfg0 = benchmark.Config(
        steps=1000,
        batch_pairs=1024,
        noise_draws=20,
        lr=0.03,
        checkpoint_every=25,
        seeds=seeds,
        cpu_threads=cpu_threads,
        device=device,
    )
    torch_device = benchmark.get_device(cfg0)
    versions = {
        "torch": torch.__version__,
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "scikit_learn": sklearn.__version__,
    }
    source_hash = _hash_file(benchmark.__file__)
    wrapper_hash = _hash_file(__file__)
    output_dir.mkdir(parents=True, exist_ok=True)
    requested = dict(
        datasets=list(datasets),
        selected_betas={name: betas[name] for name in datasets},
        methods=list(benchmark.METHODS),
        seeds=list(seeds),
        steps=1000,
        batch_pairs=1024,
        initial_learning_rate=0.03,
        device=str(torch_device),
        versions=versions,
        benchmark_source_sha256=source_hash,
        wrapper_source_sha256=wrapper_hash,
    )
    request_hash = hashlib.sha256(json.dumps(requested, sort_keys=True).encode()).hexdigest()[:16]
    benchmark.atomic_text(
        output_dir / "requests" / f"{request_hash}.json", json.dumps(requested, indent=2)
    )
    frames, ledger = [], []
    with threadpool_limits(limits=cpu_threads):
        for name in datasets:
            n, k = SETTINGS[name]
            if name != "digits" and not (data_dir / f"{name}_subset{n}_uint8.npy").is_file():
                raise FileNotFoundError(
                    f"Run python -m experiments.{name} --prepare-only to prepare {name} in {data_dir}"
                )
            X, info = benchmark.load_database(name, n, cfg0, data_dir)
            if expected_data is not None:
                expected = expected_data[name]
                for field, value in [
                    ("n", n),
                    ("k", k),
                    ("d", X.shape[1]),
                    ("data_sha256", info["data_sha256"]),
                ]:
                    if field in expected and expected[field] != value:
                        raise ValueError(f"{name}: {field} differs from the original experiment")
            geometry = benchmark.Geometry(X, torch_device)
            if expected_data is not None:
                for field, value in [("rank", geometry.r), ("nonzero_pairs", geometry.m)]:
                    if field in expected_data[name] and expected_data[name][field] != value:
                        raise ValueError(f"{name}: {field} differs from the original geometry")
            b0 = float(benchmark.beta_start(k, geometry.m, cfg0.certificate_epsilon))
            initial = {}
            for seed in seeds:
                w0 = (
                    np.random.default_rng(seed).standard_normal((k, geometry.d)) @ geometry.basis.T
                ).astype(np.float32)
                metrics = geometry.metrics(w0)
                initial[seed] = np.asarray([metrics[c] for c in METRICS])
            print(
                f"{name}: d={geometry.d}, n={n}, k={k}, beta={betas[name]:g}; {len(seeds)} seeds",
                flush=True,
            )
            for method in benchmark.METHODS:
                beta = float(betas[name]) if method == "squared_softmax" else None
                # The original kernel multiplies beta_start by a schedule value.
                # A ONE-ELEMENT schedule beta/beta_start makes beta absolute and
                # constant from update 1 through update 1000.
                multiplier = beta / b0 if beta is not None else None
                kwargs = asdict(cfg0)
                if multiplier is not None:
                    kwargs["beta_multipliers"] = (multiplier,)
                cfg = benchmark.Config(**kwargs)
                payload = dict(
                    dataset=name,
                    n=n,
                    d=geometry.d,
                    k=k,
                    method=method,
                    absolute_beta=beta,
                    data_sha256=info["data_sha256"],
                    config=asdict(cfg),
                    device=str(torch_device),
                    versions=versions,
                    benchmark_source_sha256=source_hash,
                    wrapper_source_sha256=wrapper_hash,
                    rank=geometry.r,
                    nonzero_pairs=geometry.m,
                    relative_gram_error=geometry.gram_error,
                )
                canonical = json.dumps(payload, sort_keys=True)
                signature = hashlib.sha256(canonical.encode()).hexdigest()[:16]
                run_dir = output_dir / "runs" / name / f"{method}_{signature}"
                run_dir.mkdir(parents=True, exist_ok=True)
                config_path = run_dir / "config.json"
                if config_path.exists() and json.loads(config_path.read_text()) != json.loads(
                    canonical
                ):
                    raise ValueError(f"Conflicting cached configuration: {config_path}")
                benchmark.atomic_text(config_path, json.dumps(payload, indent=2))
                for seed in seeds:
                    frame = benchmark.run_one(name, n, k, geometry, method, seed, cfg, run_dir)
                    _validate_frame(frame, name, method, seed, beta, initial[seed])
                    frame = frame.copy()
                    frame["absolute_beta"] = beta if beta is not None else np.nan
                    frame["run_directory"] = str(run_dir.relative_to(output_dir))
                    frames.append(frame)
                    ledger.append(
                        dict(
                            dataset=name,
                            method=method,
                            seed=seed,
                            absolute_beta=beta,
                            run_directory=str(run_dir.relative_to(output_dir)),
                            data_sha256=info["data_sha256"],
                            signature=signature,
                        )
                    )
    checkpoints = pd.concat(frames, ignore_index=True)
    # Include the noise statistics in both tables for independent validation.
    checkpoints["sigma_signed"] = checkpoints.noise_amplitude / np.sqrt(checkpoints.k)
    checkpoints["sigma_std"] = checkpoints.sigma_signed.abs()
    checkpoints["sigma_variance"] = checkpoints.noise_amplitude**2 / checkpoints.k
    checkpoints["variance_penalty"] = 0.5 * checkpoints.sigma_variance
    checkpoints["objective_variant"] = np.where(
        checkpoints.method.eq("tsikouras"),
        "printed_proxy_matched_parameterization",
        "unchanged_control",
    )
    endpoints = checkpoints[checkpoints.step.eq(1000)].copy()
    if len(endpoints) != len(datasets) * len(benchmark.METHODS) * len(seeds):
        raise AssertionError("Incomplete training request")
    summary = summarize_endpoints(endpoints, datasets, betas)
    for name, table in [
        ("selected_checkpoints", checkpoints),
        ("selected_endpoints", endpoints),
        ("selected_summary", summary),
    ]:
        benchmark.atomic_csv(output_dir / f"{name}.csv", table)
    benchmark.atomic_text(output_dir / "run_ledger.json", json.dumps(ledger, indent=2))
    return checkpoints, endpoints, summary
