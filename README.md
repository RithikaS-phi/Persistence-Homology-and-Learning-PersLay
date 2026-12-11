# Persistence Homology and Learning with PersLay

This project reproduces experiments from the PersLay paper and explores applications of persistent homology and neural networks to dynamical systems.

PersLay is a neural network layer that learns vector representations of persistence diagrams. This project applies PersLay to regression and classification tasks involving Lorenz and Rössler dynamical systems, alongside the ORBIT5K benchmark.

## Project Structure

```text
Persistence-Homology-and-Learning-PersLay/
│
├── data/
│   ├── lorenz_rho_dataset.npz
│   ├── lorenz_rho_h0_h1_direct.npz
│   ├── rossler_c_dataset.npz
│   ├── rossler_c_h0_h1_direct.npz
│   ├── orbit5k.npz
│   ├── orbit5k_diagrams.npz
│   └── ...
│
├── results/
│   ├── figures/
│   ├── orbit5k_results.npz
│   └── ...
│
├── Paper/
│   └── ...
│
├── src/
│   └── persistence_homology_and_learning_perslay/
│       ├── data_generation.py
│       ├── compute_persistence.py
│       ├── train_perslay_regression.py
│       ├── train_perslay_classification.py
│       ├── generate_orbit5k.py
│       └── train_perslay_orbit5k.py
│
├── tests/
│
├── third_party/
│   └── perslay/
│
├── pyproject.toml
├── uv.lock
├── .gitignore
└── README.md
```

## Requirements

- Python >= 3.11 and < 3.14
- [uv](https://docs.astral.sh/uv/)
- NVIDIA GPU (optional)

Main dependencies:

- TensorFlow
- GUDHI
- NumPy
- SciPy
- scikit-learn
- Matplotlib

## Installation

Clone the repository with its submodules:

```bash
git clone --recurse-submodules https://github.com/RithikaS-phi/Persistence-Homology-and-Learning-PersLay.git
cd Persistence-Homology-and-Learning-PersLay
```

Install the dependencies:

```bash
uv sync --locked
```

## ORBIT5K Experiment

The ORBIT5K dataset contains five classes of dynamical systems with parameter values:

```python
[2.5, 3.5, 4.0, 4.1, 4.3]
```

Each class contains 1,000 orbits, giving 5,000 orbits in total. Each orbit contains 1,000 points.

Persistence diagrams are computed using Alpha Complexes for H0 and H1.

### 1. Generate the dataset and persistence diagrams

```bash
uv run python src/persistence_homology_and_learning_perslay/generate_orbit5k.py
```

Output:

```text
data/orbit5k.npz
data/orbit5k_diagrams.npz
```

### 2. Train and evaluate PersLay

```bash
uv run python src/persistence_homology_and_learning_perslay/train_perslay_orbit5k.py
```

The experiment uses:

- 300 epochs
- Batch size of 128
- 10 random train/test splits
- 30% test data
- H0 and H1 persistence information

The script evaluates classification performance across the random splits and reports mean training accuracy, mean test accuracy, and standard deviation of test accuracy.

Output:

```text
results/orbit5k_results.npz
```

## Lorenz and Rössler Experiments

This part investigates whether persistence diagrams can represent the behaviour of chaotic dynamical systems and whether PersLay can learn their parameters and distinguish between the systems.

### 1. Generate dynamical systems

Generate Lorenz and Rössler trajectories:

```bash
uv run python src/persistence_homology_and_learning_perslay/data_generation.py
```

**Lorenz system**

- Varying parameter: rho
- Range: 26–40
- Number of parameter values: 100
- Fixed parameters: sigma = 10, beta = 8/3

**Rössler system**

- Varying parameter: c
- Range: 5–6
- Number of parameter values: 100
- Fixed parameters: a = 0.2, b = 0.2

Each trajectory contains 4,001 points after transient removal.

Outputs:

```text
data/lorenz_rho_dataset.npz
data/rossler_c_dataset.npz

results/figures/lorenz_3d_attractors.png
results/figures/rossler_3d_attractors.png
```

### 2. Compute persistence diagrams

Compute H0 and H1 persistence diagrams from sampled 3D point clouds:

```bash
uv run python src/persistence_homology_and_learning_perslay/compute_persistence.py
```

The script samples 150 points from each trajectory and computes persistence using Vietoris–Rips complexes.

Outputs:

```text
data/lorenz_rho_h0_h1_direct.npz
data/rossler_c_h0_h1_direct.npz

results/figures/lorenz_point_clouds.png
results/figures/lorenz_persistence_diagrams.png
results/figures/rossler_point_clouds.png
results/figures/rossler_persistence_diagrams.png
```

### 3. PersLay regression

Train PersLay to predict the varying system parameters:

- Lorenz: predict rho
- Rössler: predict c

The experiment compares three configurations:

- H0 only
- H1 only
- H0 + H1

Run:

```bash
uv run python src/persistence_homology_and_learning_perslay/train_perslay_regression.py
```

Evaluation metrics:

- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- R² score
- Mean baseline performance

Outputs:

```text
data/perslay_lorenz_results.npz
data/perslay_rossler_results.npz
```

### 4. PersLay classification

Train PersLay to distinguish between Lorenz and Rössler systems.

Class labels:

- 0: Lorenz
- 1: Rössler

The experiment compares H0, H1, and H0 + H1 configurations.

Run:

```bash
uv run python src/persistence_homology_and_learning_perslay/train_perslay_classification.py
```

Evaluation metrics:

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- Confusion matrix

Output:

```text
data/perslay_classification_results.npz
```

## Visualizations

The project generates:

- 3D Lorenz and Rössler attractors
- Sampled 3D point clouds
- H0 and H1 persistence diagrams

Figures are saved in:

```text
results/figures/
```

## Running Tests

Run the test suite:

```bash
uv run pytest
```

## Notes

- Generated datasets, persistence diagrams, and experiment results are stored in the repository.
- The PersLay implementation is included as a Git submodule under `third_party/`.
- Random seed 42 is used where applicable for reproducibility.
- Regression uses grouped data splits based on parameter IDs.
- Classification uses stratified data splits.
- GPU execution depends on compatibility between the NVIDIA driver, CUDA libraries, and TensorFlow.
- The ORBIT5K training script uses eager execution to avoid TensorFlow/XLA compatibility issues with the PersLay implementation.

## Reference

Carrière, M., Cuturi, M., and Oudot, S. (2020).

*PersLay: A Neural Network Layer for Persistence Diagrams and New Graph Topological Signatures.*

International Conference on Artificial Intelligence and Statistics (AISTATS).