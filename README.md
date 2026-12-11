# Persistence Homology and Learning with PersLay

This project reproduces experiments from the PersLay paper and explores extensions to dynamical systems using persistent homology and neural networks.

PersLay learns vector representations of persistence diagrams, allowing topological information to be used in machine-learning tasks.

## Project structure

```text
Persistence-Homology-and-Learning-PersLay/
├── data/                         # Generated datasets and persistence diagrams
├── results/
│   └── figures/                  # Generated visualizations
├── src/
│   └── persistence_homology_and_learning_perslay/
│       ├── 01_data_generation.py
│       ├── 02_persistence_diagram.py
│       ├── 03_train_perslay_regression.py
│       ├── 04_train_perslay_classification.py
│       ├── generate_orbit5k.py
│       └── train_test_orbit5k.py
├── tests/
├── third_party/
│   └── perslay/                  # PersLay implementation (Git submodule)
├── pyproject.toml
├── uv.lock
└── README.md
```

## Requirements

- Python >= 3.11 and < 3.14
- [uv](https://docs.astral.sh/uv/)
- NVIDIA GPU with compatible drivers for GPU acceleration (optional)

Main dependencies include TensorFlow, GUDHI, NumPy, SciPy, scikit-learn and Matplotlib.

## Installation

Clone the repository and its PersLay submodule:

```bash
git clone --recurse-submodules https://github.com/RithikaS-phi/Persistence-Homology-and-Learning-PersLay.git

cd Persistence-Homology-and-Learning-PersLay
```

If the repository was cloned without submodules:

```bash
git submodule update --init --recursive
```

Install the project dependencies:

```bash
uv sync --locked
```

## Experiments

### 1. ORBIT5K classification

This experiment uses the ORBIT5K dynamical system dataset.

**Dataset generation**

- Five parameter classes: 2.5, 3.5, 4.0, 4.1 and 4.3.
- 1,000 orbits per class (5,000 total).
- 1,000 points per orbit.
- Alpha Complex persistence diagrams in dimensions H0 and H1.

Generate the persistence diagrams:

```bash
uv run python src/persistence_homology_and_learning_perslay/generate_orbit5k.py
```

Output:

```text
data/orbit5k_diagrams.npz
```

**Training and evaluation**

```bash
uv run python src/persistence_homology_and_learning_perslay/train_test_orbit5k.py
```

The PersLay model uses separate H0 and H1 channels and a neural-network classifier.

Current experiment settings:

- 300 epochs
- Batch size: 128
- 10 random train/test splits
- Test fraction: 30%

The script reports mean training accuracy, mean test accuracy and standard deviation of test accuracy.

Results are saved in:

```text
results/orbit5k_results.npz
results/orbit5k_results_partial.npz
```

### 2. Lorenz and Rössler dynamical systems

These experiments investigate whether persistence diagrams can represent and distinguish dynamical systems.

**Step 1: Generate trajectories**

```bash
uv run python src/persistence_homology_and_learning_perslay/01_data_generation.py
```

The script generates:

- Lorenz trajectories with varying rho values from 26 to 40.
- Rössler trajectories with varying c values from 5 to 6.
- 100 parameter values per system.

Generated datasets:

```text
data/lorenz_rho_dataset.npz
data/rossler_c_dataset.npz
```

**Step 2: Compute persistence diagrams**

```bash
uv run python src/persistence_homology_and_learning_perslay/02_persistence_diagram.py
```

The script computes H0 and H1 persistence diagrams from sampled three-dimensional point clouds.

Outputs:

```text
data/lorenz_rho_h0_h1_direct.npz
data/rossler_c_h0_h1_direct.npz
```

**Step 3: Train PersLay regression models**

```bash
uv run python src/persistence_homology_and_learning_perslay/03_train_perslay_regression.py
```

The regression experiments predict the system parameter (rho or c) using:

- H0 persistence diagrams
- H1 persistence diagrams
- Combined H0 and H1 diagrams

Outputs include prediction metrics and trained model weights in the `data/` directory.

**Step 4: Train PersLay classification models**

```bash
uv run python src/persistence_homology_and_learning_perslay/04_train_perslay_classification.py
```

This experiment distinguishes Lorenz trajectories from Rössler trajectories using their persistence diagrams.

The models are evaluated using H0, H1 and combined H0/H1 information.

Classification metrics and model weights are saved in the `data/` directory.

## Visualizations

Generated figures are stored in:

```text
results/figures/
```

They include:

- Lorenz and Rössler attractors
- Three-dimensional point clouds
- Persistence diagrams
- Time evolution of trajectories

## Running tests

Run the test suite with:

```bash
uv run pytest
```

## Notes

- Generated datasets, persistence diagrams and model weights are not included in the repository. Run the corresponding scripts to generate them.
- The PersLay implementation is included as a Git submodule under `third_party/perslay`.
- GPU acceleration depends on the local NVIDIA driver and CUDA compatibility. TensorFlow may use the CPU when a compatible GPU is unavailable.
- The ORBIT5K implementation currently uses 10 random splits; this should not be confused with the 100-run evaluation reported in the reference paper.

## Reference

Carrière, M., Cuturi, M. and Oudot, S. (2020). *PersLay: A Neural Network Layer for Persistence Diagrams and New Graph Topological Signatures.*
