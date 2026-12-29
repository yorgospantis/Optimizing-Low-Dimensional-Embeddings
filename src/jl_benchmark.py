"""Large-database JL benchmark. Run with --help for configuration.
All reported optimization results and random trials are computed, never hard-coded.
"""

import argparse
import hashlib
import json
import math
import shutil
import time
import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy.spatial.distance import pdist
from sklearn.datasets import load_digits
from threadpoolctl import threadpool_limits

from experiments import CONFIGS, NAMES

VERSION = "large-adam-v1"
SETTINGS = [(cfg.NAME, cfg.INPUT["n"], cfg.INPUT["k"]) for cfg in CONFIGS]
METHODS = ("naive", "tsikouras", "squared_softmax")
LABELS = {
    "naive": "Naive",
    "tsikouras": "Tsikouras (written proxy)",
    "squared_softmax": "Squared softmax (ours)",
}
COLORS = {"naive": "#d17c30", "tsikouras": "#456eaa", "squared_softmax": "#16804a"}
STYLES = {"naive": "--", "tsikouras": "-.", "squared_softmax": "-"}
BIB = r"""@inproceedings{tsikouras2024optimization,
  title={Optimization Can Learn {Johnson--Lindenstrauss} Embeddings},
  author={Tsikouras, Nikos and Caramanis, Constantine and Tzamos, Christos},
  booktitle={Advances in Neural Information Processing Systems},
  volume={37}, year={2024}, url={https://arxiv.org/abs/2412.07242}
}
@inproceedings{kingma2015adam,
  title={Adam: A Method for Stochastic Optimization},
  author={Kingma, Diederik P. and Ba, Jimmy},
  booktitle={International Conference on Learning Representations},
  year={2015}, url={https://arxiv.org/abs/1412.6980}
}
"""


@dataclass(frozen=True)
class Config:
    steps: int = 1000
    batch_pairs: int = 1024
    noise_draws: int = 20
    lr: float = 0.03
    checkpoint_every: int = 25
    seeds: tuple = (40, 41, 42)
    beta_multipliers: tuple = (1, 4, 16, 64, 256)
    certificate_epsilon: float = 0.5
    random_trials: int = 1000
    random_seed: int = 602126
    subset_seed: int = 20261211
    cpu_threads: int = 4
    random_block: int = 8
    device: str = "auto"


def atomic_text(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def atomic_csv(path, frame):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(tmp, index=False)
    tmp.replace(path)


def atomic_npz(path, **arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    tmp.replace(path)


def sha_array(a):
    a = np.ascontiguousarray(a)
    h = hashlib.sha256()
    h.update(str(a.shape).encode())
    h.update(str(a.dtype).encode())
    h.update(a.tobytes())
    return h.hexdigest()


def get_device(cfg):
    d = (
        "cuda"
        if cfg.device == "auto" and torch.cuda.is_available()
        else ("cpu" if cfg.device == "auto" else cfg.device)
    )
    if d == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable. Choose a GPU runtime or device=cpu.")
    torch.set_num_threads(cfg.cpu_threads)
    # Avoid reduced-precision matrix products for reproducibility.
    if hasattr(torch.backends.cuda.matmul, "allow_tf32"):
        torch.backends.cuda.matmul.allow_tf32 = False
    return torch.device(d)


def download_image(name, cache):
    """Use official test splits via torchvision; fall back to Keras if available."""
    failures = []
    try:
        from torchvision import datasets

        cls = {
            "mnist": datasets.MNIST,
            "fashion_mnist": datasets.FashionMNIST,
            "cifar10": datasets.CIFAR10,
            "cifar100": datasets.CIFAR100,
        }[name]
        ds = cls(root=str(cache / "torchvision"), train=False, download=True)
        x = ds.data
        if hasattr(x, "numpy"):
            x = x.numpy()
        return np.asarray(x, dtype=np.uint8), "torchvision"
    except Exception as e:
        failures.append(f"torchvision: {type(e).__name__}: {e}")
    try:
        from tensorflow.keras import datasets

        loaders = {
            "mnist": datasets.mnist.load_data,
            "fashion_mnist": datasets.fashion_mnist.load_data,
            "cifar10": datasets.cifar10.load_data,
            "cifar100": datasets.cifar100.load_data,
        }
        (_, _), (x, _) = loaders[name]()
        return np.asarray(x, dtype=np.uint8), "tensorflow.keras.datasets"
    except Exception as e:
        failures.append(f"Keras: {type(e).__name__}: {e}")
    # Optional third mirror: useful if the original CIFAR server is blocked.
    try:
        from datasets import load_dataset

        repo = {
            "mnist": "ylecun/mnist",
            "fashion_mnist": "zalando-datasets/fashion_mnist",
            "cifar10": "uoft-cs/cifar10",
            "cifar100": "uoft-cs/cifar100",
        }[name]
        ds = load_dataset(repo, split="test")
        col = "img" if "img" in ds.column_names else "image"
        mode = "L" if name in ("mnist", "fashion_mnist") else "RGB"
        return np.stack(
            [np.asarray(row[col].convert(mode), dtype=np.uint8) for row in ds]
        ), "Hugging Face: " + repo
    except Exception as e:
        failures.append(f"Hugging Face: {type(e).__name__}: {e}")
    raise RuntimeError(
        f"Cannot download {name}. Check network or supply a subset file in {cache}.\n"
        + "\n".join(failures)
    )


def load_database(name, n, cfg, cache):
    cache = Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    if name == "digits":
        X = load_digits().data.astype(np.float64) / 16.0
        info = {"source": "scikit-learn Digits", "split": "all", "preprocessing": "pixels / 16"}
    else:
        f = cache / f"{name}_subset{n}_uint8.npy"
        meta = f.with_suffix(".json")
        if f.exists():
            x = np.load(f, allow_pickle=False)
            if meta.exists():
                info = json.loads(meta.read_text())
                if info.get("array_sha256") != sha_array(x):
                    raise ValueError(f"Cached subset hash mismatch: {f}")
                # Explicitly invalidate automatically sampled data if the requested seed changes.
                if info.get("seed") is not None and info["seed"][0] != cfg.subset_seed:
                    raise ValueError(
                        f"{f} uses a different subset seed; remove it or use a new cache directory."
                    )
            else:
                info = {
                    "source": "user-supplied subset",
                    "split": "unknown",
                    "array_sha256": sha_array(x),
                }
        else:
            x_all, source = download_image(name, cache)
            ds_index = [s[0] for s in SETTINGS].index(name)
            seed = [cfg.subset_seed, ds_index]
            ix = np.random.default_rng(np.random.SeedSequence(seed)).choice(
                len(x_all), n, replace=False
            )
            x = np.ascontiguousarray(x_all[ix], dtype=np.uint8)
            info = {
                "source": source,
                "split": "test",
                "seed": seed,
                "indices": ix.tolist(),
                "array_sha256": sha_array(x),
                "shape": list(x.shape),
            }
            tmp = f.with_suffix(".tmp.npy")
            np.save(tmp, x, allow_pickle=False)
            tmp.replace(f)
            atomic_text(meta, json.dumps(info, indent=2))
        expected_d = 784 if name in ("mnist", "fashion_mnist") else 3072
        if x.dtype != np.uint8 or x.shape[0] != n or np.prod(x.shape[1:]) != expected_d:
            raise ValueError(f"Invalid image subset: {f}, shape {x.shape}, dtype {x.dtype}")
        X = x.reshape(n, -1).astype(np.float64) / 255.0
        info = {**info, "preprocessing": "flattened pixels / 255"}
    if X.shape[0] != n or not np.isfinite(X).all():
        raise ValueError(f"Invalid data for {name}")
    return np.ascontiguousarray(X), {**info, "n": n, "d": X.shape[1], "data_sha256": sha_array(X)}


class Geometry:
    """Keep every numerical nonzero direction; no lossy PCA or sampled evaluation."""

    def __init__(self, X, device):
        self.original = X
        self.n, self.d = X.shape
        C = X - X.mean(axis=0)
        self.den = pdist(C, "sqeuclidean")
        self.keep = self.den > 0
        self.invden = 1 / self.den[self.keep]
        self.m = int(self.keep.sum())
        if self.m < 2:
            raise ValueError("Need at least two nonzero pairwise differences")
        i, j = np.triu_indices(self.n, k=1)
        self.i = i[self.keep]
        self.j = j[self.keep]
        if self.d <= self.n:
            self.X = C
            self.basis = np.eye(self.d)
            self.gram_error = 0.0
        else:
            gram = C @ C.T
            ev, V = np.linalg.eigh(gram)
            tol = np.finfo(float).eps * max(C.shape) * max(ev[-1], 1.0)
            keep = ev > tol
            self.X = V[:, keep] * np.sqrt(ev[keep])
            self.basis = (V[:, keep].T @ C) / np.sqrt(ev[keep])[:, None]
            self.gram_error = float(
                np.linalg.norm(self.X @ self.X.T - gram) / max(np.linalg.norm(gram), 1e-30)
            )
            if self.gram_error > 1e-10:
                raise ValueError("Inaccurate numerical span")
        self.X = np.ascontiguousarray(self.X)
        self.r = self.X.shape[1]
        self.device = device
        self.xt = torch.as_tensor(self.X, dtype=torch.float32, device=device)
        self.it = torch.as_tensor(self.i, dtype=torch.long, device=device)
        self.jt = torch.as_tensor(self.j, dtype=torch.long, device=device)
        self.dt = torch.as_tensor(np.sqrt(self.den[self.keep]), dtype=torch.float32, device=device)

    def batch(self, ix):
        ix = torch.as_tensor(ix, dtype=torch.long, device=self.device)
        return (self.xt[self.it[ix]] - self.xt[self.jt[ix]]) / self.dt[ix, None]

    def original_map(self, W):
        return np.asarray(W, dtype=np.float64) @ self.basis / np.sqrt(W.shape[0])

    def metrics_y(self, Y):
        q = pdist(np.asarray(Y, dtype=np.float64), "sqeuclidean")[self.keep] * self.invden
        lo, hi = float(q.min()), float(q.max())
        return {
            "D_raw": max(abs(lo - 1), abs(hi - 1)),
            "D_balanced": (hi - lo) / (hi + lo) if hi + lo > 0 else 1.0,
            "q_min": lo,
            "q_max": hi,
        }

    def metrics(self, W):
        return self.metrics_y(self.X @ np.asarray(W, dtype=np.float64).T / np.sqrt(W.shape[0]))


def beta_start(k, m, eps):
    return (k + 2) / (4 * (1 + np.sqrt(eps + 1 / (2 * np.log(m)))))


def objective(method, W, U, beta, s=None, noise=None):
    """W=sqrt(k) M. noise has shape (draws*k, r) and unit normal entries."""
    k = W.shape[0]
    y = U @ W.T / math.sqrt(k)
    e = (y * y).sum(dim=-1) - 1
    if method == "naive":
        return e.abs().max()
    if method == "squared_softmax":
        return torch.logsumexp(beta * e.square(), dim=0) / beta
    if method == "tsikouras":
        if s is None or noise is None:
            raise ValueError("Noise and amplitude required")
        # The same Gaussian matrix acts on every pair in a given draw.
        v = (U @ noise.T / math.sqrt(k)).reshape(U.shape[0], -1, k)
        z = y[:, None, :] + s * v
        err = z.square().sum(dim=-1) - 1
        # Literal printed proxy in M=W/sqrt(k), sigma=s/sqrt(k) coordinates.
        # Its penalty sigma^2/2 is s^2/(2k) in these optimizer coordinates.
        return err.abs().amax(dim=0).mean() + 0.5 * s.square() / k
    raise ValueError(method)


def gradient_checks():
    """Check all three objectives, including the derivative in the noise amplitude."""
    g = torch.Generator().manual_seed(7)
    dtype = torch.float64
    U = torch.randn(31, 9, generator=g, dtype=dtype)
    U = U / U.norm(dim=1, keepdim=True)
    W = torch.randn(5, 9, generator=g, dtype=dtype, requires_grad=True)
    v = torch.randn(5, 9, generator=g, dtype=dtype)
    v = v / v.norm()
    s = torch.tensor(0.7, dtype=dtype, requires_grad=True)
    ds = 0.31
    noise = torch.randn(4 * 5, 9, generator=g, dtype=dtype)
    h = 1e-6
    out = {}
    for method in METHODS:
        f = objective(method, W, U, 2.3, s, noise)
        pars = (W, s) if method == "tsikouras" else (W,)
        grads = torch.autograd.grad(f, pars)
        deriv = (grads[0] * v).sum().item() + (grads[1].item() * ds if len(grads) == 2 else 0)
        fd = (
            (
                objective(method, W + h * v, U, 2.3, s + h * ds, noise)
                - objective(method, W - h * v, U, 2.3, s - h * ds, noise)
            )
            / (2 * h)
        ).item()
        out[method] = abs(fd - deriv)
        if out[method] > 1e-6:
            raise AssertionError((method, out[method]))
    return out


def signature(name, n, k, cfg, info, device):
    payload = {
        "version": VERSION,
        "dataset": name,
        "n": n,
        "k": k,
        "config": asdict(cfg),
        "data_sha256": info["data_sha256"],
        "device": str(device),
        "torch": torch.__version__,
        "numpy": np.__version__,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16], payload


def run_one(name, n, k, G, method, seed, cfg, out):
    out = Path(out)
    tag = f"{method}_seed{seed}"
    csv = out / f"{tag}.csv"
    npz = out / f"{tag}_map.npz"
    done = out / f"{tag}_done.json"
    if done.exists() and csv.exists() and npz.exists():
        frame = pd.read_csv(csv)
        if int(frame.step.iloc[-1]) == cfg.steps:
            print(f"  reused {name} {method} seed={seed}", flush=True)
            return frame
    # Original-coordinate Gaussian initialization projected to the shared basis.
    W0 = np.random.default_rng(seed).standard_normal((k, G.d)) @ G.basis.T
    W = torch.nn.Parameter(torch.tensor(W0, dtype=torch.float32, device=G.device))
    s = (
        torch.nn.Parameter(torch.tensor(1.0, dtype=torch.float32, device=G.device))
        if method == "tsikouras"
        else None
    )
    opt = torch.optim.Adam(
        [W] + ([s] if s is not None else []), lr=cfg.lr, betas=(0.9, 0.999), eps=1e-8
    )
    pairs_rng = np.random.default_rng(seed + 100000)
    noise_rng = torch.Generator(device=G.device).manual_seed(seed + 200000)
    b0 = beta_start(k, G.m, cfg.certificate_epsilon)
    rows = []
    start = time.perf_counter()

    def record(step, phase, beta, loss):
        metrics = G.metrics(W.detach().cpu().numpy())
        rows.append(
            dict(
                dataset=name,
                n=n,
                k=k,
                method=method,
                seed=seed,
                step=step,
                phase=phase,
                beta=beta,
                train_loss=loss,
                seconds=time.perf_counter() - start,
                noise_amplitude=float(s.detach().item()) if s is not None else 0.0,
                nonzero_pairs=G.m,
                **metrics,
            )
        )

    record(0, 0, np.nan, np.nan)
    for step in range(1, cfg.steps + 1):
        phase = min(
            (step - 1) * len(cfg.beta_multipliers) // cfg.steps, len(cfg.beta_multipliers) - 1
        )
        beta = float(b0 * cfg.beta_multipliers[phase])
        ix = pairs_rng.integers(G.m, size=cfg.batch_pairs)
        U = G.batch(ix)
        noise = (
            torch.randn((cfg.noise_draws * k, G.r), device=G.device, generator=noise_rng)
            if s is not None
            else None
        )
        opt.param_groups[0]["lr"] = cfg.lr * (
            0.15 + 0.85 * (1 + math.cos(math.pi * (step - 1) / max(cfg.steps - 1, 1))) / 2
        )
        opt.zero_grad(set_to_none=True)
        loss = objective(method, W, U, beta, s, noise)
        loss.backward()
        opt.step()
        if step % cfg.checkpoint_every == 0 or step == cfg.steps:
            lv = float(loss.detach().item())
            if not np.isfinite(lv) or not torch.isfinite(W).all().item():
                raise FloatingPointError((name, method, seed, step))
            record(step, phase + 1, beta if method == "squared_softmax" else np.nan, lv)
            if step == cfg.steps or step % max(cfg.checkpoint_every, 250) == 0:
                print(
                    f"  {name} {method} seed={seed} step={step}: D={rows[-1]['D_balanced']:.5f}",
                    flush=True,
                )
    # Independently recompute from the original-coordinate map and original data.
    W_np = W.detach().cpu().numpy()
    M = G.original_map(W_np)
    d0 = pdist(G.original, "sqeuclidean")
    keep = d0 > 0
    q = pdist(G.original @ M.T, "sqeuclidean")[keep] / d0[keep]
    lo, hi = float(q.min()), float(q.max())
    verify = (hi - lo) / (hi + lo) if lo + hi > 0 else 1.0
    if abs(verify - rows[-1]["D_balanced"]) > 1e-8 or keep.sum() != G.m:
        raise AssertionError((name, method, seed, verify, rows[-1]))
    scale = math.sqrt(2 / (lo + hi)) if lo + hi > 0 else 1.0
    frame = pd.DataFrame(rows)
    atomic_csv(csv, frame)
    atomic_npz(
        npz,
        W=W_np,
        M_raw=M,
        M_balanced=M * scale,
        scale=scale,
        noise_amplitude=float(s.detach().item()) if s is not None else 0.0,
    )
    atomic_text(
        done,
        json.dumps(
            {
                "final_D_balanced": verify,
                "verification_error": abs(verify - rows[-1]["D_balanced"]),
                "steps": cfg.steps,
            },
            indent=2,
        ),
    )
    return frame


def random_reference(name, n, k, G, cfg, out):
    """Independent Gaussian projections, exact all-pairs metrics, resumable trial CSV."""
    path = Path(out) / "random_trials.csv"
    rows = []
    if path.exists():
        rows = pd.read_csv(path).to_dict("records")
    if [int(r["trial"]) for r in rows] != list(range(len(rows))) or len(rows) > cfg.random_trials:
        raise ValueError("Invalid random trial checkpoint")
    # Orthogonal projection to the numerical data span preserves the Gaussian law.
    # Double precision projection and all-pair evaluation for the reference lines.
    xd = torch.as_tensor(G.X, dtype=torch.float64, device=G.device)
    for a in range(len(rows), cfg.random_trials, cfg.random_block):
        b = min(a + cfg.random_block, cfg.random_trials)
        W = np.stack(
            [
                np.random.default_rng(np.random.SeedSequence([cfg.random_seed, t])).standard_normal(
                    (k, G.r)
                )
                / math.sqrt(k)
                for t in range(a, b)
            ]
        )
        wt = torch.as_tensor(W, dtype=torch.float64, device=G.device)
        with torch.no_grad():
            Y = torch.matmul(xd[None, :, :], wt.transpose(1, 2)).cpu().numpy()
        for t, y in zip(range(a, b), Y):
            rows.append(dict(dataset=name, n=n, k=k, trial=t, **G.metrics_y(y)))
        atomic_csv(path, pd.DataFrame(rows))
        if b == cfg.random_trials or b % 100 == 0:
            print(f"  {name} random projections {b}/{cfg.random_trials}", flush=True)
    return pd.DataFrame(rows)


def prepare(root, cfg, settings):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    data = {}
    for name, n, k in settings:
        X, info = load_database(name, n, cfg, root / "data")
        data[name] = (X, info)
        print(f"{NAMES[name]}: n={n}, d={X.shape[1]}, k={k}, source={info['source']}", flush=True)
    atomic_text(
        root / "data_manifest.json", json.dumps({k: v[1] for k, v in data.items()}, indent=2)
    )
    return data


def benchmark(root, cfg, settings, data):
    root = Path(root)
    device = get_device(cfg)
    print("Device:", device, flush=True)
    traces = []
    trials = []
    manifest = {}
    with threadpool_limits(limits=cfg.cpu_threads):
        for name, n, k in settings:
            X, info = data[name]
            G = Geometry(X, device)
            key, payload = signature(name, n, k, cfg, info, device)
            out = root / "runs" / f"{name}_{key}"
            out.mkdir(parents=True, exist_ok=True)
            atomic_text(
                out / "config.json",
                json.dumps(
                    {
                        **payload,
                        "rank": G.r,
                        "nonzero_pairs": G.m,
                        "relative_gram_error": G.gram_error,
                    },
                    indent=2,
                ),
            )
            manifest[name] = str(out.relative_to(root))
            print(f"\n{NAMES[name]}: {G.m:,} nonzero pairs, coordinate dimension {G.r}", flush=True)
            for seed in cfg.seeds:
                for method in METHODS:
                    traces.append(run_one(name, n, k, G, method, seed, cfg, out))
            trials.append(random_reference(name, n, k, G, cfg, out))
            del G
    atomic_text(root / "run_manifest.json", json.dumps(manifest, indent=2))
    return pd.concat(traces, ignore_index=True), pd.concat(trials, ignore_index=True)


def validate_complete(traces, trials, cfg, settings):
    for name, n, k in settings:
        t = traces[traces.dataset == name]
        r = trials[trials.dataset == name]
        expected_steps = sorted(
            set(
                [0, cfg.steps]
                + list(range(cfg.checkpoint_every, cfg.steps + 1, cfg.checkpoint_every))
            )
        )
        for seed in cfg.seeds:
            for method in METHODS:
                a = t[(t.seed == seed) & (t.method == method)]
                if sorted(a.step.tolist()) != expected_steps:
                    raise AssertionError((name, seed, method, "missing/duplicate steps"))
        if len(t) != len(expected_steps) * len(cfg.seeds) * len(METHODS):
            raise AssertionError("Unexpected runs")
        if sorted(r.trial.tolist()) != list(range(cfg.random_trials)):
            raise AssertionError("Incomplete random trials")
    if not np.isfinite(traces.D_balanced).all() or not np.isfinite(trials.D_balanced).all():
        raise ValueError("Nonfinite results")


def summarize(traces, trials, cfg, settings):
    validate_complete(traces, trials, cfg, settings)
    endpoints = traces[traces.step == cfg.steps].copy()
    rows = []
    for name, n, k in settings:
        r = {"dataset": name, "n": n, "k": k}
        for method in METHODS:
            vals = endpoints[(endpoints.dataset == name) & (endpoints.method == method)].D_balanced
            r[method] = vals.mean()
            r[method + "_std"] = vals.std(ddof=1) if len(vals) > 1 else 0.0
        v = trials[trials.dataset == name].D_balanced
        r["random_avg"] = v.mean()
        r["random_min"] = v.min()
        r["winner"] = min(METHODS, key=lambda m: r[m])
        rows.append(r)
    return pd.DataFrame(rows), endpoints


def plot_convergence(traces, summary, settings, cfg, out):
    ncols = min(3, len(settings))
    nrows = math.ceil(len(settings) / ncols)
    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(4.1 * ncols, 3.05 * nrows + 0.65),
        sharex=True,
        sharey=True,
        squeeze=False,
    )
    for ax, (name, n, k) in zip(axes.flat, settings):
        s = summary[summary.dataset == name].iloc[0]
        for m in METHODS:
            vals = (
                traces[(traces.dataset == name) & (traces.method == m)].groupby("step").D_balanced
            )
            mean = vals.mean()
            std = vals.std(ddof=1).fillna(0)
            x = mean.index.to_numpy()
            y = mean.to_numpy()
            sd = std.to_numpy()
            ax.plot(x, y, label=LABELS[m], color=COLORS[m], linestyle=STYLES[m], linewidth=2)
            ax.fill_between(
                x,
                np.clip(y - sd, 0, 1),
                np.clip(y + sd, 0, 1),
                color=COLORS[m],
                alpha=0.10,
                linewidth=0,
            )
        ax.axhline(
            s.random_avg,
            color="#555555",
            linestyle="--",
            linewidth=1.5,
            label="Average Distortion (Random)",
        )
        ax.axhline(
            s.random_min,
            color="#555555",
            linestyle=":",
            linewidth=1.7,
            label="Minimum Distortion (Random)",
        )
        ax.set_title(f"{NAMES[name]} ($n={n:,}$, $k={k}$)", fontsize=10)
        ax.set_xlim(0, cfg.steps)
        ax.set_ylim(0, 1.02)
        ax.grid(alpha=0.18)
        ax.tick_params(labelsize=9)
    for ax in list(axes.flat)[len(settings) :]:
        ax.set_visible(False)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=3,
        frameon=False,
        fontsize=9,
        bbox_to_anchor=(0.5, 0.995),
    )
    fig.supxlabel("Adam updates", y=0.02, fontsize=11)
    fig.supylabel("Maximum relative squared-distance distortion", x=0.012, fontsize=11)
    fig.tight_layout(rect=(0.035, 0.055, 1, 0.88 if nrows == 1 else 0.89))
    for ext in ("pdf", "png"):
        fig.savefig(Path(out) / f"jl_convergence.{ext}", dpi=200, bbox_inches="tight")
    return fig


def export_latex(summary, cfg, settings, out):
    out = Path(out)
    lines = []
    for _, r in summary.iterrows():
        best = min(r[m] for m in METHODS)
        vals = [
            (r"\textbf{" + f"{r[m]:.4f}" + "}") if r[m] == best else f"{r[m]:.4f}" for m in METHODS
        ]
        lines.append(
            " & ".join(
                [
                    NAMES[r.dataset],
                    f"{int(r.n):,}",
                    str(int(r.k)),
                    *vals,
                    f"{r.random_avg:.4f}",
                    f"{r.random_min:.4f}",
                ]
            )
            + r" \\"
        )
    wins = int((summary.winner == "squared_softmax").sum())
    total = len(summary)
    default = Config()
    full = tuple(settings) == tuple(SETTINGS) and all(
        getattr(cfg, f) == getattr(default, f)
        for f in (
            "steps",
            "batch_pairs",
            "noise_draws",
            "lr",
            "checkpoint_every",
            "seeds",
            "beta_multipliers",
            "certificate_epsilon",
            "random_trials",
            "random_seed",
            "subset_seed",
        )
    )
    dataset_text = (
        r"We use $2{,}048$ points from each of MNIST, Fashion-MNIST, CIFAR-10 and CIFAR-100 with $k=64$, together with the complete Digits dataset ($n=1{,}797$, $k=24$)."
        if tuple(settings) == tuple(SETTINGS)
        else "We use the datasets and dimensions listed in Table~\\ref{tab:jl-adam}."
    )
    text = (
        r"""% Requires graphicx and booktabs. Add references_experiments.bib to your bibliography.
\section{Experimental evidence}
\label{sec:experiments}

\paragraph{Motivation and protocol.}
To assess whether smoothing the worst-case distortion improves learned
Johnson--Lindenstrauss embeddings independently of the optimizer, we compare
squared softmax against the naive maximum-distortion loss and the written
experimental proxy of \citet{tsikouras2024optimization} (Appendix B.1).
"""
        + dataset_text
        + "\n"
        + r"""Each embedding is trained separately on its dataset. All three methods use
Adam \citep{kingma2015adam} with """
        + f"{cfg.steps:,}"
        + r""" updates, a common cosine-decaying learning
rate (initially $"""
        + f"{cfg.lr:g}"
        + r"""$), and """
        + str(cfg.batch_pairs)
        + r""" matched sampled pairs per update. We average
final distortion over """
        + str(len(cfg.seeds))
        + r""" matched Gaussian initializations. The Tsikouras proxy
uses """
        + str(cfg.noise_draws)
        + r""" Gaussian draws per update, while squared softmax uses the calibrated
initial inverse temperature and five continuation stages in total.
We measure maximum relative squared-distance distortion over every nonzero
pair, applying the same optimal positive scalar rescaling to every map.
Following \citet{tsikouras2024optimization}, we also compare with the mean
and minimum distortion of """
        + f"{cfg.random_trials:,}"
        + r""" independent Gaussian projections.

\begin{table}[!htbp]
\centering
\small
\resizebox{\linewidth}{!}{%
\begin{tabular}{lrrrrrrr}
\toprule
Dataset & $n$ & $k$ & Naive & Tsikouras & Ours & Random avg. & Random min. \\
\midrule
"""
        + "\n".join(lines)
        + r"""
\bottomrule
\end{tabular}}
\caption{Mean final maximum relative squared-distance distortion over matched Adam runs.
Bold marks the best optimized method; random references are computed separately.
Lower is better.}
\label{tab:jl-adam}
\end{table}

\begin{figure}[!htbp]
\centering
\includegraphics[width=\linewidth]{figures/jl_convergence.pdf}
\caption{All-pairs maximum distortion during Adam optimization. Curves are means over
matched initializations; shaded bands show one sample standard deviation.
Horizontal lines indicate the average and minimum distortion of random Gaussian maps.}
\label{fig:jl-adam}
\end{figure}

\paragraph{Results.}
Squared softmax attains the lowest mean final distortion among the three
optimized objectives in """
        + f"{wins} of {total}"
        + r""" settings. These experiments compare attained
distortion under matched Adam updates, not equal computational cost. The
practical endpoints are not claimed to be second-order stationary points.
"""
    )
    # Natbib commands avoided to make the fragment portable across manuscript styles.
    text = text.replace(r"\citet{", r"\cite{").replace(r"\citep{", r"\cite{")
    text = text.replace(
        "experimental proxy of " + r"\cite{", "experimental proxy of Tsikouras et al.~" + r"\cite{"
    )
    text = text.replace(r"Following \cite{", r"Following Tsikouras et al.~\cite{")
    if not full:
        text = "% DEVELOPMENT / NONDEFAULT RUN: not the complete primary benchmark.\n" + text
    if len(cfg.seeds) == 1:
        text = text.replace("1 matched Gaussian initializations", "one Gaussian initialization")
    if len(cfg.beta_multipliers) != 5:
        text = text.replace(
            "five continuation stages", f"{len(cfg.beta_multipliers)} continuation stages"
        )
    atomic_text(out / "experimental_section.tex", text)
    atomic_text(out / "references_experiments.bib", BIB)


def export_results(root, cfg, settings, traces, trials):
    root = Path(root)
    out = root / "output"
    figdir = out / "figures"
    figdir.mkdir(parents=True, exist_ok=True)
    summary, endpoints = summarize(traces, trials, cfg, settings)
    atomic_csv(out / "summary.csv", summary)
    atomic_csv(out / "final_endpoints.csv", endpoints)
    atomic_csv(out / "all_checkpoints.csv", traces)
    atomic_csv(out / "random_trials.csv", trials)
    atomic_text(out / "configuration.json", json.dumps(asdict(cfg), indent=2))
    fig = plot_convergence(traces, summary, settings, cfg, figdir)
    export_latex(summary, cfg, settings, out)
    for f in ("data_manifest.json", "run_manifest.json"):
        if (root / f).exists():
            shutil.copy2(root / f, out / f)
    return summary, fig


def package_results(root):
    root = Path(root)
    out = root / "output"
    archive = root / "jl_results.zip"
    manifest = json.loads((root / "run_manifest.json").read_text())
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for p in sorted(out.rglob("*")):
            if p.is_file():
                z.write(p, p.relative_to(out))
        for path in manifest.values():
            for p in sorted((root / path).glob("*")):
                if p.is_file():
                    z.write(p, p.relative_to(root))
        # Include exact small image subsets and the sampling manifests, not large download caches.
        for p in sorted((root / "data").glob("*_subset*_uint8.*")):
            if p.is_file():
                z.write(p, p.relative_to(root))
    return archive


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", default="jl_work")
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    p.add_argument("--datasets", nargs="+", choices=list(NAMES), default=list(NAMES))
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--random-trials", type=int, default=1000)
    p.add_argument("--seeds", type=int, nargs="+", default=[40, 41, 42])
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--lr", type=float, default=0.03)
    p.add_argument("--batch-pairs", type=int, default=1024)
    p.add_argument("--download-only", action="store_true")
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    root = Path(a.root)
    cfg = Config(
        steps=a.steps,
        random_trials=a.random_trials,
        seeds=tuple(a.seeds),
        device=a.device,
        cpu_threads=a.threads,
        lr=a.lr,
        batch_pairs=a.batch_pairs,
    )
    settings = [s for s in SETTINGS if s[0] in a.datasets]
    if a.smoke:
        cfg = Config(
            steps=5,
            random_trials=5,
            seeds=(40,),
            checkpoint_every=1,
            device=a.device,
            cpu_threads=a.threads,
            batch_pairs=128,
        )
        settings = [s for s in SETTINGS if s[0] == "digits"]
        root = root / "smoke"
    assert (
        cfg.steps > 0
        and cfg.random_trials > 0
        and cfg.batch_pairs > 0
        and cfg.cpu_threads > 0
        and cfg.lr > 0
        and len(cfg.seeds) == len(set(cfg.seeds))
    )
    print("Gradient checks:", gradient_checks(), flush=True)
    data = prepare(root, cfg, settings)
    if a.download_only:
        return
    traces, trials = benchmark(root, cfg, settings, data)
    summary, fig = export_results(root, cfg, settings, traces, trials)
    plt.close(fig)
    print(summary.to_string(index=False), flush=True)
    print("Results ZIP:", package_results(root), flush=True)


if __name__ == "__main__":
    main()
