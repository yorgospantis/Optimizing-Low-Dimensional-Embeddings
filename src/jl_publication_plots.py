"""Publication plots for the fixed-beta comparisons.

No training or historical-reference loading occurs here. Pass the selected
summary/checkpoint frames explicitly; all curves show ordinary checkpoint
means, without smoothing or best-so-far selection.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MultipleLocator

from experiments import NAMES

METHODS = ("squared_softmax", "tsikouras", "naive")
LABELS = ("Ours", "Gaussian Sampler", "Naive")
COLORS = ("#16804A", "#E8C65A", "#7A8694")
SUMMARY_COLUMNS = ("D_balanced_mean", "tsikouras_mean", "naive_mean")
SEEDS = (40, 41, 42)
STEPS = tuple(range(0, 1001, 25))


def _datasets(datasets):
    datasets = tuple(datasets)
    if len(datasets) not in (2, 5):
        raise ValueError("Choose two or five datasets for this layout.")
    if len(set(datasets)) != len(datasets) or not set(datasets) <= set(NAMES):
        raise ValueError("Dataset names must be distinct supported benchmark names.")
    return datasets


def _require_columns(frame, columns):
    missing = set(columns) - set(frame.columns)
    if missing:
        raise ValueError("Missing columns: " + ", ".join(sorted(missing)))


def _axes(datasets, y_label, curves=False):
    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42})
    two = len(datasets) == 2
    fig = plt.figure(figsize=(10.2, 4.9) if two else (14.4, 8.9))
    if two:
        grid = fig.add_gridspec(1, 4)
        positions = ((0, 0), (0, 2))
    else:
        grid = fig.add_gridspec(2, 6)
        positions = [(0, 0), (0, 2), (0, 4), (1, 1), (1, 3)]
    axes = []
    for index, (dataset, (row, start)) in enumerate(zip(datasets, positions)):
        ax = fig.add_subplot(grid[row, start : start + 2], sharey=axes[0] if axes else None)
        axes.append(ax)
        ax.set_title(NAMES[dataset], fontsize=13, fontweight="semibold", pad=12)
        ax.set_ylim(0, 1.0)
        ax.yaxis.set_major_locator(MultipleLocator(0.2))
        ax.tick_params(labelsize=9.5)
        if index not in (0, 3):
            ax.tick_params(axis="y", labelleft=False)
        ax.grid(axis="y", color="#d7dce0", linewidth=0.7, alpha=0.7, zorder=0)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color("#9da4aa")
    fig.supylabel(y_label, x=0.018, fontsize=12)
    fig.subplots_adjust(
        left=0.085,
        right=0.985,
        bottom=0.22 if two else 0.16,
        top=0.79 if two and curves else 0.88 if curves else 0.91,
        wspace=0.65,
        hspace=0.45,
    )
    return fig, axes


def _save(fig, output_stem):
    output_stem = Path(output_stem)
    output_stem.parent.mkdir(parents=True, exist_ok=True)
    for extension in ("pdf", "png"):
        fig.savefig(
            output_stem.with_suffix("." + extension),
            dpi=200,
            bbox_inches="tight",
            facecolor="white",
        )
    return fig


def plot_bars(summary, datasets, output_stem):
    """Plot final three-seed means for each dataset.

    Required columns are dataset, D_balanced_mean (ours), tsikouras_mean,
    and naive_mean. The selected fixed beta is never reranked by this helper.
    The label "Best distortion" refers to the final mean at the selected beta.
    CSV files retain individual seeds and deviations.
    """
    datasets = _datasets(datasets)
    _require_columns(summary, ("dataset", *SUMMARY_COLUMNS))
    if summary.dataset.duplicated().any():
        raise ValueError("Expected exactly one summary row per dataset.")
    if not set(datasets) <= set(summary.dataset):
        raise ValueError("The summary does not contain every requested dataset.")
    selected = summary.set_index("dataset").loc[list(datasets)]
    if "runs" in selected and not selected.runs.eq(len(SEEDS)).all():
        raise ValueError("The bar summary must contain three runs per dataset.")
    if "step" in selected and not selected.step.eq(1000).all():
        raise ValueError("The bar summary must use final update-1000 values.")
    means = selected[list(SUMMARY_COLUMNS)].to_numpy(float)
    if not np.isfinite(means).all() or (means < 0).any() or (means > 1 + 1e-10).any():
        raise ValueError("Balanced distortion means must be finite and in [0, 1].")
    two = len(datasets) == 2
    if two:
        plt.rcParams.update(
            {"font.family": "DejaVu Sans", "pdf.fonttype": 42, "axes.titleweight": "semibold"}
        )
        fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.7), sharey=True)
    else:
        fig, axes = _axes(datasets, "Best distortion")
    upper = max(0.9, float(means.max()) + 0.12)
    for ax, dataset, values in zip(axes, datasets, means):
        ax.set_ylim(0, upper)
        ax.bar(
            np.arange(3),
            values,
            width=0.60,
            color=COLORS,
            edgecolor="white",
            linewidth=0.8,
            zorder=3,
        )
        for position, value in enumerate(values):
            ax.text(
                position,
                value + 0.021,
                f"{value:.4f}",
                ha="center",
                va="bottom",
                fontsize=11 if two else 10.5,
                color="#202020",
            )
        ax.set_xticks(np.arange(3), LABELS)
        ax.get_xticklabels()[0].set_fontweight("bold")
        ax.tick_params(axis="x", labelsize=9.5 if two else 9, length=0, pad=8)
        ax.set_xlim(-0.65, 2.65)
        if two:
            ax.tick_params(axis="y", labelsize=10)
            ax.yaxis.set_major_locator(MultipleLocator(0.2))
            ax.grid(axis="y", color="#d7dce0", linewidth=0.7, alpha=0.7, zorder=0)
            ax.set_axisbelow(True)
            ax.set_title(NAMES[dataset], fontsize=13, pad=13)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            for side in ("left", "bottom"):
                ax.spines[side].set_color("#9da4aa")
    title = "Performance of three objectives across different datasets"
    if two:
        fig.supxlabel(title, y=0.025, fontsize=12)
        fig.supylabel("Best distortion", x=0.018, fontsize=12)
        fig.subplots_adjust(left=0.10, right=0.985, bottom=0.20, top=0.88, wspace=0.22)
    else:
        fig.suptitle(title, x=0.5, y=0.995, fontsize=15, fontweight="normal")
        fig.subplots_adjust(top=0.89, bottom=0.065, hspace=0.45)
    return _save(fig, output_stem)


def _validate_checkpoints(checkpoints, datasets, x_axis):
    columns = ("dataset", "method", "seed", "step", "D_balanced")
    _require_columns(checkpoints, columns + (("seconds",) if x_axis == "seconds" else ()))
    frame = checkpoints[checkpoints.dataset.isin(datasets)].copy().reset_index(drop=True)
    keys = ["dataset", "method", "seed", "step"]
    if frame.duplicated(keys).any():
        raise ValueError("Duplicate checkpoint keys.")
    if set(frame.dataset) != set(datasets) or set(frame.method) != set(METHODS):
        raise ValueError("Requested datasets must contain all three objectives.")
    expected_count = len(datasets) * len(METHODS) * len(SEEDS) * len(STEPS)
    if len(frame) != expected_count:
        raise ValueError("Expected three matched seeds and 41 checkpoints for every objective.")
    metrics = frame.D_balanced.to_numpy(float)
    if not np.isfinite(metrics).all() or (metrics < 0).any() or (metrics > 1 + 1e-10).any():
        raise ValueError("Checkpoint balanced distortions must be finite and in [0, 1].")
    for dataset in datasets:
        for method in METHODS:
            part = frame[frame.dataset.eq(dataset) & frame.method.eq(method)]
            if tuple(sorted(part.seed.unique())) != SEEDS:
                raise ValueError(f"Expected seeds {SEEDS}: {dataset}/{method}.")
            for seed in SEEDS:
                run = part[part.seed.eq(seed)].sort_values("step")
                if tuple(run.step) != STEPS:
                    raise ValueError(
                        f"Missing or unexpected checkpoints: {dataset}/{method}/{seed}."
                    )
                if x_axis == "seconds":
                    timestamps = run.seconds.to_numpy(float)
                    if not np.isfinite(timestamps).all() or (np.diff(timestamps) < 0).any():
                        raise ValueError("Recorded timestamps must be finite and nondecreasing.")
                    frame.loc[run.index, "elapsed_seconds"] = timestamps - timestamps[0]
    return frame


def plot_distortion(checkpoints, datasets, output_stem, x_axis="step"):
    """Plot mean checkpoint distortion against updates or recorded elapsed time.

    For seconds, subtract each run's step-zero timestamp before averaging
    across seeds at each common update. Recorded times include subsequent
    checkpoint evaluation/logging and exclude preparation and initial
    evaluation. They are not a dedicated runtime benchmark.
    """
    if x_axis not in ("step", "seconds"):
        raise ValueError("x_axis must be 'step' or 'seconds'.")
    datasets = _datasets(datasets)
    frame = _validate_checkpoints(checkpoints, datasets, x_axis)
    fig, axes = _axes(datasets, "Balanced distortion", curves=True)
    styles = ("-", "--", "--")
    for ax, dataset in zip(axes, datasets):
        maximum_x = 0.0
        for method, label, color, style in zip(METHODS, LABELS, COLORS, styles):
            part = frame[frame.dataset.eq(dataset) & frame.method.eq(method)]
            groups = part.groupby("step", sort=True)
            curve = groups.D_balanced.mean()
            x = (
                curve.index.to_numpy(float)
                if x_axis == "step"
                else groups.elapsed_seconds.mean().to_numpy()
            )
            maximum_x = max(maximum_x, float(x[-1]))
            ax.plot(
                x,
                curve.to_numpy(),
                label=label,
                color=color,
                linestyle=style,
                linewidth=2.3 if method == "squared_softmax" else 1.9,
            )
        ax.set_xlim(0, 1000 if x_axis == "step" else max(maximum_x * 1.025, 1e-9))
        if x_axis == "step":
            ax.xaxis.set_major_locator(MultipleLocator(200))
    handles, labels = axes[0].get_legend_handles_labels()
    legend = fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=3,
        frameon=False,
        bbox_to_anchor=(0.5, 0.95),
        fontsize=11,
        handlelength=2.6,
    )
    legend.get_texts()[0].set_fontweight("bold")
    fig.supxlabel(
        "Adam updates" if x_axis == "step" else "Recorded elapsed time (seconds)",
        y=0.035,
        fontsize=12,
    )
    fig.suptitle(
        "Distortion of three objectives across different datasets",
        x=0.5,
        y=0.995,
        fontsize=15,
        fontweight="normal",
    )
    fig.subplots_adjust(top=0.84, bottom=0.105, hspace=0.45)
    legend.set_bbox_to_anchor((0.5, 0.95))
    return _save(fig, output_stem)
