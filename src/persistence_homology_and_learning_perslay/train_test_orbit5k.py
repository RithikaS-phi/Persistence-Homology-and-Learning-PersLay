
import random
from pathlib import Path

import numpy as np
import tensorflow as tf

from sklearn.model_selection import ShuffleSplit
from perslay.perslay import PerslayModel


# --------------------------------------------------
# Reproducibility
# --------------------------------------------------

SEED = 42

random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)


# --------------------------------------------------
# Experiment settings
# --------------------------------------------------

EPOCHS = 300
BATCH_SIZE = 128
N_SPLITS = 10
TEST_SIZE = 0.30
PROMINENCE_POINTS = 500

ROOT = Path(__file__).resolve().parents[2]
DATA_FILE = ROOT / "data" / "orbit5k_diagrams.npz"
RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# Load persistence diagrams
# --------------------------------------------------

data = np.load(DATA_FILE)

D0_original = data["D0"].astype(np.float32)
D1_original = data["D1"].astype(np.float32)

n0 = data["n0"]
n1 = data["n1"]

y = data["y"].astype(np.int32)

print("Dataset loaded:", len(y), "samples")
print("Classes:", np.unique(y, return_counts=True))


# --------------------------------------------------
# prom(500): retain the 500 points farthest
# from the diagonal in each diagram
# --------------------------------------------------

def prominent_diagrams(diagrams, lengths, k=500):
    """
    Select the k points with largest persistence
    from each diagram.

    The third coordinate is the validity mask:
    1 = valid point, 0 = padding.
    """

    n_samples = len(diagrams)

    output = np.zeros(
        (n_samples, k, 3),
        dtype=np.float32,
    )

    for i in range(n_samples):

        points = diagrams[i, :lengths[i], :2]

        if len(points) == 0:
            continue

        persistence = points[:, 1] - points[:, 0]

        # Largest persistence first
        indices = np.argsort(-persistence, kind="stable")[:k]

        selected = points[indices]

        count = len(selected)

        output[i, :count, :2] = selected
        output[i, :count, 2] = 1.0

    return output


D0_raw = prominent_diagrams(
    D0_original, n0, PROMINENCE_POINTS
)

D1_raw = prominent_diagrams(
    D1_original, n1, PROMINENCE_POINTS
)

print("H0 shape:", D0_raw.shape)
print("H1 shape:", D1_raw.shape)


# No additional numerical features
F = np.empty((len(y), 0), dtype=np.float32)

# One-hot labels
L = np.eye(5, dtype=np.float32)[y]


# --------------------------------------------------
# Preprocessing
# --------------------------------------------------

def normalize_diagrams_for_split(D0_arr, D1_arr, train_idx):

    D0 = D0_arr.copy()
    D1 = D1_arr.copy()

    m0_all = D0[..., 2] > 0
    m1_all = D1[..., 2] > 0

    # Square root of squared Alpha Complex filtration values
    D0[m0_all, :2] = np.sqrt(
        np.maximum(D0[m0_all, :2], 0.0)
    )

    D1[m1_all, :2] = np.sqrt(
        np.maximum(D1[m1_all, :2], 0.0)
    )

    # Birth/death -> birth/persistence
    D0[m0_all, 1] = np.maximum(
        D0[m0_all, 1] - D0[m0_all, 0], 0.0
    )

    D1[m1_all, 1] = np.maximum(
        D1[m1_all, 1] - D1[m1_all, 0], 0.0
    )

    # Training-set maxima, independently for H0 and H1
    m0_train = D0[train_idx, ..., 2] > 0
    m1_train = D1[train_idx, ..., 2] > 0

    values0 = D0[train_idx][..., :2][m0_train]
    values1 = D1[train_idx][..., :2][m1_train]

    max0 = (
        np.max(values0, axis=0)
        if len(values0) else np.ones(2)
    )

    max1 = (
        np.max(values1, axis=0)
        if len(values1) else np.ones(2)
    )

    max0 = np.where(max0 > 0, max0, 1.0)
    max1 = np.where(max1 > 0, max1, 1.0)

    D0[m0_all, :2] = np.clip(
        D0[m0_all, :2] / max0,
        0.0,
        1.0 - 1e-6,
    )

    D1[m1_all, :2] = np.clip(
        D1[m1_all, :2] / max1,
        0.0,
        1.0 - 1e-6,
    )

    return D0, D1


# --------------------------------------------------
# PersLay configuration
# Pm(25, 25, 10, top-5)
# --------------------------------------------------

plp = {}

plp["pweight"] = "grid"
plp["pweight_init"] = tf.keras.initializers.RandomUniform(
    1.0, 1.0
)
plp["pweight_size"] = (10, 10)
plp["pweight_bnds"] = (
    (-0.001, 1.001),
    (-0.001, 1.001),
)
plp["pweight_train"] = True

plp["layer"] = "PermutationEquivariant"
plp["lpeq"] = [
    (25, None),
    (25, "max"),
]

plp["lweight_init"] = tf.keras.initializers.RandomUniform(
    0.0, 1.0
)
plp["lbias_init"] = tf.keras.initializers.RandomUniform(
    0.0, 1.0
)
plp["lgamma_init"] = tf.keras.initializers.RandomUniform(
    0.0, 1.0
)

plp["layer_train"] = True
plp["perm_op"] = "topk"
plp["keep"] = 5
plp["final_model"] = "identity"

# Separate PersLay channels for H0 and H1
perslay_parameters = [
    plp.copy(),
    plp.copy(),
]


# --------------------------------------------------
# Model
# --------------------------------------------------

def create_model():

    rho = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(250,)),
        tf.keras.layers.Dense(64, activation="relu"),
        tf.keras.layers.Dense(5, activation="softmax"),
    ])

    model = PerslayModel(
        name="PersLay_ORBIT5K",
        diagdim=2,
        perslay_parameters=perslay_parameters,
        rho=rho,
    )

    # Paper: adam(0.01, 0., 300)
    # EMA decay = 0.0, so no effective averaging is applied.
    optimizer = tf.keras.optimizers.Adam(
        learning_rate=0.01,
        epsilon=1e-4,
    )

    model.compile(
        optimizer=optimizer,
        loss=tf.keras.losses.CategoricalCrossentropy(),
        metrics=[
            tf.keras.metrics.CategoricalAccuracy()
        ],
        run_eagerly=True,
    )

    return model


# --------------------------------------------------
# 100 independent 70/30 splits
# --------------------------------------------------

splitter = ShuffleSplit(
    n_splits=N_SPLITS,
    test_size=TEST_SIZE,
    random_state=SEED,
)

train_accuracies = []
test_accuracies = []

for split_number, (train_idx, test_idx) in enumerate(
    splitter.split(np.arange(len(y))),
    start=1,
):

    print(
        f"\n========== Split "
        f"{split_number}/{N_SPLITS} =========="
    )

    # Preprocess using training-set statistics
    D0, D1 = normalize_diagrams_for_split(
        D0_raw,
        D1_raw,
        train_idx,
    )

    # Fresh model for every split
    model = create_model()

    model.fit(
        x=[
            [D0[train_idx], D1[train_idx]],
            F[train_idx],
        ],
        y=L[train_idx],
        validation_data=(
            [
                [D0[test_idx], D1[test_idx]],
                F[test_idx],
            ],
            L[test_idx],
        ),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        shuffle=True,
        verbose=1,
    )

    train_results = model.evaluate(
        [
            [D0[train_idx], D1[train_idx]],
            F[train_idx],
        ],
        L[train_idx],
        verbose=0,
    )

    test_results = model.evaluate(
        [
            [D0[test_idx], D1[test_idx]],
            F[test_idx],
        ],
        L[test_idx],
        verbose=0,
    )

    train_accuracies.append(train_results[1])
    test_accuracies.append(test_results[1])

    print(f"Train accuracy: {train_results[1]:.4f}")
    print(f"Test accuracy:  {test_results[1]:.4f}")

    # Save progress after every split
    np.savez(
        RESULTS_DIR / "orbit5k_results_partial.npz",
        train_accuracies=np.asarray(train_accuracies),
        test_accuracies=np.asarray(test_accuracies),
    )


# --------------------------------------------------
# Final results
# --------------------------------------------------

mean_train = np.mean(train_accuracies)
mean_test = np.mean(test_accuracies)
std_test = np.std(test_accuracies)

print("\n========== FINAL RESULTS ==========")
print(f"Mean train accuracy: {mean_train:.4f}")
print(f"Mean test accuracy:  {mean_test:.4f}")
print(f"Std test accuracy:   {std_test:.4f}")

np.savez(
    RESULTS_DIR / "orbit5k_results.npz",
    train_accuracies=np.asarray(train_accuracies),
    test_accuracies=np.asarray(test_accuracies),
    mean_train_accuracy=mean_train,
    mean_test_accuracy=mean_test,
    std_test_accuracy=std_test,
)

print(
    "\nResults saved to:",
    RESULTS_DIR / "orbit5k_results.npz",
)
