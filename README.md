<div align="center">
<h1>Optimizing Low-Dimensional Embeddings</h1>

**Yorgos Pantis<sup>1,2</sup>, Nikos Tsikouras<sup>1,2</sup>, Vasileios Nakos<sup>1,2</sup>, Christos Tzamos<sup>1,2</sup>**

<sup>1</sup>National and Kapodistrian University of Athens, Greece<br>
<sup>2</sup>Archimedes, Athena Research Center, Greece<br>

[![arXiv coming soon](https://img.shields.io/badge/arXiv-coming%20soon-red?logo=arxiv&logoColor=white)](#citation)
[![License](https://img.shields.io/badge/License-MIT-red.svg)](https://opensource.org/licenses/MIT)

</div>

## Abstract

Embeddings have a fundamental role in machine learning, enabling algorithms to process data efficiently while preserving their geometric structure. The increasing dimensionality of modern datasets and model representations makes the development of effective dimensionality reduction methods particularly important. The Johnson–Lindenstrauss (JL) lemma provides a theoretical foundation for dimensionality reduction while preserving all pairwise distances.

In this work, we introduce a *simple* squared-softmax objective for directly learning linear embeddings, combining strong theoretical guarantees with empirical performance. This objective admits provable guarantees under standard gradient-based optimization techniques and can go beyond worst-case JL bounds by exploiting the geometry of the input data. We prove that our objective recovers the JL guarantee including the tight leading constants $4$ and $8$. We further extend our simple objective with one extra term that matches the optimal data-dependent dimension bound.

We complement our theoretical analysis with experiments on five real-world datasets (MNIST, Fashion-MNIST, CIFAR-10, CIFAR-100, and Digits), demonstrating that our approach achieves up to 57% lower distortion than existing optimization-based methods. Our results establish a simple and theoretically grounded approach to learning low-dimensional embeddings through standard gradient-based optimization techniques.

## Citation

Please use this provisional BibTeX entry to cite the manuscript.

```bibtex
@unpublished{pantisOptimizingLowDimensionalEmbeddings,
  title  = {Optimizing Low-Dimensional Embeddings},
  author = {Pantis, Yorgos and Tsikouras, Nikos and Nakos, Vasileios and Tzamos, Christos},
  note   = {Manuscript}
}
```

## Project Structure

Each dataset folder defines its input checks, embedding dimension, and fixed β. All five use the same training and evaluation code.

```text
experiments/
├── mnist/
├── fashion_mnist/
├── cifar10/
├── cifar100/
└── digits/
src/
├── experiment.py             # Dataset preparation and command-line interface
├── jl_data.py                # Sampling and input verification
├── jl_benchmark.py           # Objectives, optimization and all-pairs evaluation
├── jl_reproduce.py           # Fixed-beta runs and summaries across seeds
└── jl_publication_plots.py   # Figure generation
01_datasets.ipynb
02_best_beta_experiments.ipynb
validate_results.py
```

## Getting Started

Run the following commands from the repository root with Python 3.11.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python validate_results.py --objective-only
```

The last command checks all three gradients and verifies the Gaussian objective against its direct formula. It requires no datasets or training.

### Run Digits offline

Digits comes with scikit-learn. The following commands train the three objectives with three seeds each, then independently verify the nine learned maps against every nonzero pair of input points.

```bash
python -m experiments.digits
python validate_results.py digits
```

### Run the image experiments

Choose a command below. The first run downloads missing inputs and checks the sampled images against the original checksums. Append `--prepare-only` to prepare and verify inputs without training.

```bash
python -m experiments.mnist
python -m experiments.fashion_mnist
python -m experiments.cifar10
python -m experiments.cifar100
```

To run and validate all five datasets, use the following commands. Completed runs are reused when their input, configuration, source, and library versions match.

```bash
python -m experiments
python validate_results.py
```

### Notebooks

Start JupyterLab with `python -m jupyterlab`. Use [01_datasets.ipynb](01_datasets.ipynb) to inspect sources and prepare inputs. Use [02_best_beta_experiments.ipynb](02_best_beta_experiments.ipynb) to train selected datasets, inspect local runs, and generate the manuscript figures.

All data, learned maps, summaries, validation reports, and figures are generated locally. Git ignores `data/`, `results/`, `validation/`, and `figures/`.

## Experimental Protocol

- Each image experiment embeds 2,048 points from the official test split into 64 dimensions. Digits uses all 1,797 points and an embedding dimension of 24.
- The three objectives are squared softmax, the naive maximum absolute error, and the Gaussian expectation with a variance penalty from Appendix B.1 of [Tsikouras et al. (2024)](https://arxiv.org/abs/2412.07242). We use the same optimizer and matched initial maps for all three.
- Each seed (40, 41, 42) runs for 1,000 Adam updates with 1,024 sampled pair directions per update. The learning rate starts at 0.03 and follows a cosine schedule. The Gaussian objective uses 20 noise draws per update.
- Evaluation measures the maximum relative squared-distance error after optimal scalar rescaling over every nonzero pair. The summary reports the mean and sample standard deviation at the final update.
- The fixed β values were selected from 60 candidates using the same seeds as the final evaluation. The baselines received no equivalent search. The commands above use the selected values directly.

## License

This project is released under the [MIT License](LICENSE).
