"""Validate locally generated fixed-beta experiments.

The objective is checked against its direct M,sigma formula and derivatives.
Saved maps are evaluated independently in the original coordinates, using
every nonzero pair and a non-BLAS projection calculation. No training runs
are launched.
"""

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.spatial.distance import pdist
from sklearn.datasets import load_digits

from experiments import BEST_BETAS as BETAS
from experiments import DATASETS, EXPECTED_DATA
from src import jl_benchmark as benchmark

ROOT = Path(__file__).resolve().parent
METHODS = ("naive", "tsikouras", "squared_softmax")
SEEDS = (40, 41, 42)
METRICS = ("D_raw", "D_balanced", "q_min", "q_max")
STEPS = list(range(0, 1001, 25))
TOL = 2e-9


def sha_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def sha_array(array):
    array = np.ascontiguousarray(array)
    digest = hashlib.sha256()
    digest.update(str(array.shape).encode())
    digest.update(str(array.dtype).encode())
    digest.update(array.tobytes())
    return digest.hexdigest()


def close(actual, expected, message, tolerance=TOL):
    a, b = np.asarray(actual, dtype=float), np.asarray(expected, dtype=float)
    assert a.shape == b.shape, (message, a.shape, b.shape)
    error = float(np.max(np.abs(a - b)))
    assert math.isfinite(error) and error <= tolerance, f"{message}: {error} > {tolerance}"
    return error


def load_points(name, n):
    if name == "digits":
        points = load_digits().data.astype(np.float64) / 16.0
    else:
        raw = np.load(ROOT / "data" / f"{name}_subset{n}_uint8.npy", allow_pickle=False)
        assert raw.dtype == np.uint8 and len(raw) == n
        points = raw.reshape(n, -1).astype(np.float64) / 255.0
    return np.ascontiguousarray(points)


def validate_objective():
    """Use frozen Gaussian samples to test the literal loss and its gradients."""
    torch.set_num_threads(4)
    generator = torch.Generator().manual_seed(941)
    cases = []
    for k, amplitude in ((3, 0.73), (8, -0.37), (64, 0.73)):
        draws, rank = 4, 7
        U = torch.randn(19, rank, generator=generator, dtype=torch.float64)
        U = U / U.norm(dim=1, keepdim=True)
        W = torch.randn(k, rank, generator=generator, dtype=torch.float64, requires_grad=True)
        s = torch.tensor(amplitude, dtype=torch.float64, requires_grad=True)
        noise = torch.randn(draws * k, rank, generator=generator, dtype=torch.float64)
        implemented = benchmark.objective("tsikouras", W, U, 1.0, s, noise)
        M, sigma_signed = W / math.sqrt(k), s / math.sqrt(k)
        samples = M[None, :, :] + sigma_signed * noise.reshape(draws, k, rank)
        projected = torch.einsum("br,lkr->blk", U, samples)
        direct = (projected.square().sum(-1) - 1).abs().amax(
            dim=0
        ).mean() + sigma_signed.square() / 2
        implemented_grad = torch.autograd.grad(implemented, (W, s), retain_graph=True)
        direct_grad = torch.autograd.grad(direct, (W, s), retain_graph=True)
        errors = dict(
            k=k,
            signed_amplitude=amplitude,
            direct_formula_error=abs(float((implemented - direct).detach())),
            W_gradient_error=float((implemented_grad[0] - direct_grad[0]).abs().max()),
            s_gradient_error=abs(float(implemented_grad[1] - direct_grad[1])),
        )
        assert (
            max(
                errors[key]
                for key in ("direct_formula_error", "W_gradient_error", "s_gradient_error")
            )
            < 1e-11
        )
        direction = torch.randn(k, rank, generator=generator, dtype=torch.float64)
        direction = direction / direction.norm()
        ds, eps = 0.31, 1e-6
        plus = benchmark.objective("tsikouras", W + eps * direction, U, 1.0, s + eps * ds, noise)
        minus = benchmark.objective("tsikouras", W - eps * direction, U, 1.0, s - eps * ds, noise)
        derivative = (implemented_grad[0] * direction).sum() + implemented_grad[1] * ds
        errors["finite_difference_error"] = abs(
            float(((plus - minus) / (2 * eps) - derivative).detach())
        )
        assert errors["finite_difference_error"] < 1e-6
        cases.append(errors)
    return dict(
        status="passed",
        cases=cases,
        objective="E_Z max_u | ||(M+sigma Z)u||^2 - 1 | + sigma^2/2",
        coordinates="M=W/sqrt(k), sigma^2=s^2/k; s is a signed amplitude",
        implemented_penalty="s^2/(2k)",
        expectation_estimator="Mean across Gaussian draws of per-draw minibatch maxima",
    )


def validate_dataset(dataset, objective_checks):
    """Validate one dataset against its inputs and the running source code."""
    started = time.perf_counter()
    results = ROOT / "results" / dataset
    output = ROOT / "validation" / dataset
    kernel_hash = sha_file(ROOT / "src" / "jl_benchmark.py")
    wrapper_hash = sha_file(ROOT / "src" / "jl_reproduce.py")
    if not (results / "run_ledger.json").is_file():
        raise FileNotFoundError(f"Run python -m experiments.{dataset} before validation.")
    ledger = json.loads((results / "run_ledger.json").read_text())
    checkpoints = pd.read_csv(results / "selected_checkpoints.csv")
    endpoints = pd.read_csv(results / "selected_endpoints.csv")
    summary = pd.read_csv(results / "selected_summary.csv").set_index("dataset")
    expected_keys = {(d, m, s) for d in (dataset,) for m in METHODS for s in SEEDS}
    assert len(ledger) == len(endpoints) == len(expected_keys) and len(checkpoints) == len(
        expected_keys
    ) * len(STEPS)
    assert set(zip(endpoints.dataset, endpoints.method, endpoints.seed)) == expected_keys
    assert set(zip(checkpoints.dataset, checkpoints.method, checkpoints.seed)) == expected_keys
    assert not checkpoints.duplicated(["dataset", "method", "seed", "step"]).any()
    assert not endpoints.duplicated(["dataset", "method", "seed"]).any()
    assert set(summary.index) == {dataset} and len(summary) == 1
    ledger_map = {(item["dataset"], item["method"], item["seed"]): item for item in ledger}
    assert set(ledger_map) == expected_keys
    assert endpoints.step.eq(1000).all()
    for frame in (checkpoints, endpoints):
        assert np.isfinite(frame[list(METRICS)].to_numpy()).all()
        assert np.isfinite(frame.loc[frame.step.gt(0), "train_loss"]).all()
        assert np.isfinite(frame[["seconds", "noise_amplitude"]].to_numpy()).all()
        assert frame.q_min.ge(0).all() and (frame.q_max >= frame.q_min).all()
        assert (frame.q_max + frame.q_min).gt(0).all()
        assert frame.D_balanced.between(0, 1).all()
        assert (
            frame.loc[frame.method.eq("tsikouras"), "objective_variant"]
            .eq("printed_proxy_matched_parameterization")
            .all()
        )
        close(
            frame.D_raw,
            np.maximum(abs(frame.q_min - 1), abs(frame.q_max - 1)),
            "raw metric identity",
        )
        close(
            frame.D_balanced,
            (frame.q_max - frame.q_min) / (frame.q_max + frame.q_min),
            "balanced metric identity",
        )
        close(frame.sigma_signed, frame.noise_amplitude / np.sqrt(frame.k), "signed sigma")
        close(
            frame.sigma_std,
            abs(frame.noise_amplitude) / np.sqrt(frame.k),
            "sigma standard deviation",
        )
        close(frame.sigma_variance, frame.noise_amplitude**2 / frame.k, "sigma variance")
        close(frame.variance_penalty, frame.noise_amplitude**2 / (2 * frame.k), "variance penalty")

    rows, initial_errors, verified_data = [], [], {}
    name = dataset
    target = EXPECTED_DATA[name]
    n, d, k, pair_count = (target[key] for key in ("n", "d", "k", "nonzero_pairs"))
    points = load_points(name, n)
    assert points.shape == (n, d) and np.isfinite(points).all()
    data_hash = sha_array(points)
    assert data_hash == target["data_sha256"]
    verified_data[name] = data_hash
    original_distances = pdist(points, "sqeuclidean")
    keep = original_distances > 0
    assert int(keep.sum()) == pair_count
    denominator = original_distances[keep]
    beta0 = (k + 2) / (4 * (1 + math.sqrt(0.5 + 1 / (2 * math.log(pair_count)))))
    for method in METHODS:
        for seed in SEEDS:
            part = checkpoints[
                (checkpoints.dataset == name)
                & (checkpoints.method == method)
                & (checkpoints.seed == seed)
            ].sort_values("step")
            endpoint = endpoints[
                (endpoints.dataset == name)
                & (endpoints.method == method)
                & (endpoints.seed == seed)
            ].iloc[0]
            assert part.step.tolist() == STEPS
            assert (
                part.n.eq(n).all()
                and part.k.eq(k).all()
                and part.nonzero_pairs.eq(pair_count).all()
            )
            assert part.seconds.is_monotonic_increasing
            assert part.phase.iloc[0] == 0 and math.isnan(part.beta.iloc[0])
            matched_initials = checkpoints[
                (checkpoints.dataset == name) & (checkpoints.seed == seed) & checkpoints.step.eq(0)
            ]
            for _, other in matched_initials.iterrows():
                initial_errors.append(
                    close(
                        part.iloc[0][list(METRICS)],
                        other[list(METRICS)],
                        "matched initial maps",
                        1e-10,
                    )
                )
            close(endpoint[list(METRICS)], part.iloc[-1][list(METRICS)], "endpoint/checkpoint")
            if method in ("naive", "squared_softmax"):
                assert part.noise_amplitude.eq(0).all()
            else:
                close(float(part.noise_amplitude.iloc[0]), 1.0, "noise initialization", 0.0)
            if method == "squared_softmax":
                close(
                    part.loc[part.step.gt(0), "beta"], np.full(40, BETAS[name]), "fixed beta", 1e-12
                )
                assert part.loc[part.step.gt(0), "phase"].eq(1).all()
            else:
                assert part.beta.isna().all()

            entry = ledger_map[(name, method, seed)]
            assert entry["data_sha256"] == data_hash
            run_dir = (results / entry["run_directory"]).resolve()
            run_dir.relative_to(results.resolve())
            assert set(part.run_directory) == {entry["run_directory"]}
            config = json.loads((run_dir / "config.json").read_text())
            assert (
                config["dataset"],
                config["method"],
                config["n"],
                config["d"],
                config["k"],
                config["rank"],
            ) == (name, method, n, d, k, target["rank"])
            assert config["data_sha256"] == data_hash and config["nonzero_pairs"] == pair_count
            assert config["benchmark_source_sha256"] == kernel_hash
            assert config["wrapper_source_sha256"] == wrapper_hash
            assert (
                hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:16]
                == entry["signature"]
            )
            cfg = config["config"]
            for key, value in {
                "steps": 1000,
                "batch_pairs": 1024,
                "noise_draws": 20,
                "lr": 0.03,
                "checkpoint_every": 25,
                "certificate_epsilon": 0.5,
                "seeds": list(SEEDS),
                "device": "cpu",
                "cpu_threads": 4,
            }.items():
                assert cfg[key] == value, (key, cfg[key], value)
            if method == "squared_softmax":
                close(float(config["absolute_beta"]), BETAS[name], "configured fixed beta", 0.0)
                close(
                    np.asarray(cfg["beta_multipliers"]) * beta0,
                    np.array([BETAS[name]]),
                    "configured beta multiplier",
                    1e-12,
                )
            else:
                assert config["absolute_beta"] is None

            prefix = run_dir / f"{method}_seed{seed}"
            single = pd.read_csv(prefix.with_suffix(".csv"))
            assert single.step.tolist() == STEPS
            close(single[list(METRICS)], part[list(METRICS)], "per-run/global record agreement")
            marker = json.loads(Path(str(prefix) + "_done.json").read_text())
            assert marker["steps"] == 1000 and math.isfinite(marker["verification_error"])
            close(marker["final_D_balanced"], float(endpoint.D_balanced), "completion marker")
            with np.load(Path(str(prefix) + "_map.npz"), allow_pickle=False) as arrays:
                assert {"W", "M_raw", "M_balanced", "scale", "noise_amplitude"} <= set(arrays.files)
                for key in arrays.files:
                    assert np.isfinite(arrays[key]).all(), (name, method, seed, key)
                W, raw_map, balanced_map = arrays["W"], arrays["M_raw"], arrays["M_balanced"]
                scale, amplitude = float(arrays["scale"]), float(arrays["noise_amplitude"])
                sigma = abs(amplitude) / math.sqrt(k)
                close(amplitude, float(endpoint.noise_amplitude), "saved noise amplitude")
                assert W.shape == (k, target["rank"])
                assert raw_map.shape == balanced_map.shape == (k, d) and scale > 0
                close(balanced_map, raw_map * scale, "saved balanced map")
                projected = np.einsum("nd,kd->nk", points, raw_map, optimize=False)
                assert np.isfinite(projected).all()
                q = pdist(projected, "sqeuclidean")[keep] / denominator
                assert np.isfinite(q).all()
                lo, hi = float(q.min()), float(q.max())
                raw_D, balanced_D = max(abs(lo - 1), abs(hi - 1)), (hi - lo) / (hi + lo)
                metric_error = close(
                    [raw_D, balanced_D, lo, hi],
                    endpoint[list(METRICS)],
                    "independent all-pairs metrics",
                )
                scale_error = close(scale, math.sqrt(2 / (lo + hi)), "independent balancing scale")
                balanced_projected = np.einsum("nd,kd->nk", points, balanced_map, optimize=False)
                balanced_q = pdist(balanced_projected, "sqeuclidean")[keep] / denominator
                assert np.isfinite(balanced_q).all()
                applied_D = float(np.max(abs(balanced_q - 1)))
                balanced_map_error = close(
                    applied_D, float(endpoint.D_balanced), "balanced map raw distortion"
                )
            rows.append(
                dict(
                    dataset=name,
                    method=method,
                    seed=seed,
                    n=n,
                    d=d,
                    k=k,
                    nonzero_pairs=pair_count,
                    data_sha256=data_hash,
                    D_raw_direct=raw_D,
                    D_balanced_direct=balanced_D,
                    q_min_direct=lo,
                    q_max_direct=hi,
                    balanced_map_D_raw=applied_D,
                    noise_amplitude=amplitude,
                    effective_sigma=sigma,
                    effective_variance=sigma * sigma,
                    paper_variance_penalty=sigma * sigma / 2,
                    max_metric_error=metric_error,
                    scale_error=scale_error,
                    balanced_map_error=balanced_map_error,
                    all_arrays_finite=True,
                )
            )
        final = endpoints[(endpoints.dataset == name) & (endpoints.method == method)]
        prefix = "D_balanced" if method == "squared_softmax" else method
        close(
            float(summary.loc[name, prefix + "_mean"]),
            float(final.D_balanced.mean()),
            "summary mean",
        )
        close(
            float(summary.loc[name, prefix + "_std"]),
            float(final.D_balanced.std(ddof=1)),
            "summary SD",
        )
    print(f"Validated {name}: nine final maps and 369 checkpoints.", flush=True)

    table = pd.DataFrame(rows)
    report = dict(
        status="passed",
        completed_runs=len(ledger),
        checkpoints=len(checkpoints),
        training_kernel_sha256=kernel_hash,
        wrapper_sha256=wrapper_hash,
        validator_sha256=sha_file(__file__),
        objective_checks=objective_checks,
        data_hashes=verified_data,
        all_saved_arrays_and_recomputed_metrics_finite=True,
        max_metric_error=float(table.max_metric_error.max()),
        max_balanced_map_error=float(table.balanced_map_error.max()),
        max_scale_error=float(table.scale_error.max()),
        max_initial_metric_error=max(initial_errors),
        effective_sigma_definition="abs(s)/sqrt(k); the signed amplitude s is unconstrained",
        independent_map_evaluation="Original points and saved maps, numpy.einsum optimize=False and scipy.pdist; no training geometry or metric routine is used.",
        tolerance=TOL,
        elapsed_seconds=time.perf_counter() - started,
    )
    output.mkdir(parents=True, exist_ok=True)
    table.to_csv(output / "final_results_validation.csv", index=False)
    (output / "final_results_validation.json").write_text(json.dumps(report, indent=2) + "\n")
    print(
        json.dumps(
            {
                key: report[key]
                for key in (
                    "status",
                    "completed_runs",
                    "checkpoints",
                    "max_metric_error",
                    "max_balanced_map_error",
                    "elapsed_seconds",
                )
            },
            indent=2,
        ),
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "dataset", nargs="?", choices=DATASETS, help="Omit to validate all five datasets."
    )
    parser.add_argument(
        "--objective-only",
        action="store_true",
        help="Check losses and gradients without training or data.",
    )
    args = parser.parse_args()
    if not __debug__:
        parser.error("Validation requires assertions. Run Python without -O.")
    checks = validate_objective()
    print("Gradient errors:", benchmark.gradient_checks())
    if not args.objective_only:
        for dataset in (args.dataset,) if args.dataset else DATASETS:
            validate_dataset(dataset, checks)


if __name__ == "__main__":
    main()
