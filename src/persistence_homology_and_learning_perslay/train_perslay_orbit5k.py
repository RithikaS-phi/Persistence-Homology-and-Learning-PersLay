
"""
Reproduce the PersLay ORBIT5K classification experiment.

Input:
    data/orbit5k_diagrams.npz

Output:
    results/orbit5k_results.npz
"""

import random
from pathlib import Path

import gudhi.representations as tda
import numpy as np
import tensorflow as tf

from sklearn.model_selection import ShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler
from perslay.perslay import PerslayModel


# Reproducibility
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

# Paper settings
EPOCHS = 300
BATCH_SIZE = 128
N_RUNS = 10
TEST_SIZE = 0.30
PROMINENCE_POINTS = 500

ROOT = Path(__file__).resolve().parents[2]
DATA_FILE = ROOT / "data" / "orbit5k_diagrams.npz"
RESULTS_DIR = ROOT / "results"


def load_data():
    """Load persistence diagrams and labels."""
    with np.load(DATA_FILE) as data:
        D0 = data["D0"]
        D1 = data["D1"]
        n0 = data["n0"]
        n1 = data["n1"]
        labels = data["y"].astype(np.int32)

    diagrams0 = [D0[i, :n0[i]] for i in range(len(n0))]
    diagrams1 = [D1[i, :n1[i]] for i in range(len(n1))]

    return diagrams0, diagrams1, labels


def preprocess_diagrams(diagrams):
    """Apply the preprocessing pipeline used in the authors' tutorial."""
    pipeline = Pipeline([
        ("Selector", tda.DiagramSelector(use=True, point_type="finite")),
        ("ProminentPoints", tda.ProminentPoints(
            use=True, num_pts=PROMINENCE_POINTS
        )),
        ("Scaler", tda.DiagramScaler(
            use=True,
            scalers=[([0, 1], MinMaxScaler())],
        )),
        ("Padding", tda.Padding(use=True)),
    ])

    max_points = max(len(diagram) for diagram in diagrams)
    num_points = min(PROMINENCE_POINTS, max_points)

    pipeline.set_params(ProminentPoints__num_pts=num_points)

    return np.asarray(pipeline.fit_transform(diagrams), dtype=np.float32)


def create_model():
    """Create the ORBIT5K PersLay architecture."""
    parameters = {
        "pweight": "grid",
        "pweight_init": tf.keras.initializers.RandomUniform(1.0, 1.0),
        "pweight_size": (10, 10),
        "pweight_bnds": ((-0.001, 1.001), (-0.001, 1.001)),
        "pweight_train": True,
        "layer": "PermutationEquivariant",
        "lpeq": [(25, None), (25, "max")],
        "lweight_init": tf.keras.initializers.RandomUniform(0.0, 1.0),
        "lbias_init": tf.keras.initializers.RandomUniform(0.0, 1.0),
        "lgamma_init": tf.keras.initializers.RandomUniform(0.0, 1.0),
        "layer_train": True,
        "perm_op": "topk",
        "keep": 5,
        "final_model": "identity",
    }

    rho = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(250,)),
        tf.keras.layers.Dense(5, activation="sigmoid"),
    ])

    model = PerslayModel(
        name="PersLay_ORBIT5K",
        diagdim=2,
        perslay_parameters=[
            parameters.copy(),
            parameters.copy(),
        ],
        rho=rho,
    )

    # Adam(learning_rate=0.01); decay rate 1.0 means constant learning rate.
    learning_rate = tf.keras.optimizers.schedules.ExponentialDecay(
        initial_learning_rate=0.01,
        decay_steps=20,
        decay_rate=1.0,
        staircase=True,
    )

    optimizer = tf.keras.optimizers.Adam(
        learning_rate=learning_rate,
        epsilon=1e-4,
    )

    model.compile(
        optimizer=optimizer,
        loss=tf.keras.losses.CategoricalCrossentropy(),
        metrics=[tf.keras.metrics.CategoricalAccuracy()],
        run_eagerly=True,
    )

    return model


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    diagrams0, diagrams1, labels = load_data()

    print("Dataset:", len(labels), "samples")
    print("Classes:", np.unique(labels, return_counts=True))

    # Preprocess H0 and H1 independently
    D0 = preprocess_diagrams(diagrams0)
    D1 = preprocess_diagrams(diagrams1)

    print("H0 shape:", D0.shape)
    print("H1 shape:", D1.shape)

    features = np.empty((len(labels), 0), dtype=np.float32)
    targets = np.eye(5, dtype=np.float32)[labels]

    splitter = ShuffleSplit(
        n_splits=N_RUNS,
        test_size=TEST_SIZE,
        random_state=SEED,
    )

    test_accuracies = []

    for run, (train_idx, test_idx) in enumerate(
        splitter.split(labels), start=1
    ):
        print(f"\n========== Run {run}/{N_RUNS} ==========")

        train_diagrams = [
            D0[train_idx],
            D1[train_idx],
        ]
        test_diagrams = [
            D0[test_idx],
            D1[test_idx],
        ]

        train_inputs = [train_diagrams, features[train_idx]]
        test_inputs = [test_diagrams, features[test_idx]]

        model = create_model()

        model.fit(
            train_inputs,
            targets[train_idx],
            validation_data=(test_inputs, targets[test_idx]),
            epochs=EPOCHS,
            batch_size=BATCH_SIZE,
            shuffle=True,
            verbose=1,
        )

        results = model.evaluate(
            test_inputs,
            targets[test_idx],
            verbose=0,
        )

        test_accuracies.append(float(results[1]))
        print(f"Test accuracy: {results[1]:.4f}")

    mean_accuracy = np.mean(test_accuracies)
    std_accuracy = np.std(test_accuracies)

    print("\n========== FINAL RESULTS ==========")
    print(f"Mean test accuracy: {mean_accuracy:.4f}")
    print(f"Std test accuracy:  {std_accuracy:.4f}")

    output_file = RESULTS_DIR / "orbit5k_results.npz"

    np.savez_compressed(
        output_file,
        test_accuracies=np.asarray(test_accuracies),
        mean_test_accuracy=mean_accuracy,
        std_test_accuracy=std_accuracy,
    )

    print("\nResults saved:", output_file)


if __name__ == "__main__":
    main()