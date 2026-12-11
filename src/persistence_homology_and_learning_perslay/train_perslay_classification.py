
"""
Classify Lorenz and Rössler dynamical systems using PersLay.

Class 0: Lorenz
Class 1: Rössler

Compare H0, H1 and H0 + H1.

Inputs:
    data/lorenz_rho_h0_h1_direct.npz
    data/rossler_c_h0_h1_direct.npz

Output:
    data/perslay_classification_results.npz
"""

from pathlib import Path

import gudhi.tensorflow.perslay as prsl
import numpy as np
import tensorflow as tf

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split


ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"

# Reproducibility
SEED = 42
tf.keras.utils.set_random_seed(SEED)

# PersLay settings
IMAGE_SIZE = (16, 16)
VARIANCE = 0.01
DIAGRAM_BOUNDS = (0.6, 2.0)

# Training settings
BATCH_SIZE = 64
LEARNING_RATE = 1e-3
EPOCHS = 50
PATIENCE = 10
FEATURE_CLIP = 10.0

MODES = {
    "H0": [0],
    "H1": [1],
    "BOTH": [0, 1],
}


def load_data():
    """Load and combine Lorenz and Rössler persistence diagrams."""
    files = [
        DATA_DIR / "lorenz_rho_h0_h1_direct.npz",
        DATA_DIR / "rossler_c_h0_h1_direct.npz",
    ]

    diagrams = []

    for key in ("h0", "h1"):
        combined = []

        for file in files:
            with np.load(file, allow_pickle=True) as data:
                combined.extend(
                    np.asarray(d, dtype=np.float32).reshape(-1, 2).tolist()
                    for d in data[key]
                )

        diagrams.append(
            tf.ragged.constant(
                combined,
                ragged_rank=1,
                dtype=tf.float32,
            )
        )

    # 0 = Lorenz, 1 = Rössler
    with np.load(files[0], allow_pickle=True) as lorenz:
        n_lorenz = len(lorenz["h0"])

    with np.load(files[1], allow_pickle=True) as rossler:
        n_rossler = len(rossler["h0"])

    labels = np.concatenate([
        np.zeros(n_lorenz, dtype=np.float32),
        np.ones(n_rossler, dtype=np.float32),
    ])

    return diagrams, labels


def split_data(labels):
    """Create stratified training, validation and test sets."""
    indices = np.arange(len(labels))

    train_val_idx, test_idx = train_test_split(
        indices,
        test_size=0.20,
        random_state=SEED,
        stratify=labels,
    )

    train_idx, val_idx = train_test_split(
        train_val_idx,
        test_size=0.20,
        random_state=SEED,
        stratify=labels[train_val_idx],
    )

    return train_idx, val_idx, test_idx


def select_diagrams(diagrams, indices):
    return [tf.gather(d, indices) for d in diagrams]


def make_encoder(bound):
    """Create a PersLay encoder."""
    return prsl.Perslay(
        phi=prsl.GaussianPerslayPhi(
            image_size=IMAGE_SIZE,
            image_bnds=((0.0, bound), (0.0, bound)),
            variance=VARIANCE,
        ),
        weight=prsl.PowerPerslayWeight(
            constant=1.0,
            power=1.0,
        ),
        perm_op=tf.math.reduce_sum,
        rho=tf.keras.layers.Activation("linear"),
    )


class PersLayClassifier(tf.keras.Model):
    def __init__(self, mode):
        super().__init__()

        self.used = MODES[mode]

        self.encoders = [
            make_encoder(DIAGRAM_BOUNDS[i]) for i in self.used
        ]

        self.norms = [
            tf.keras.layers.Normalization(axis=-1)
            for _ in self.used
        ]

        self.flatten = tf.keras.layers.Flatten()

        self.mlp = tf.keras.Sequential([
            tf.keras.layers.Dense(32, activation="relu"),
            tf.keras.layers.Dense(16, activation="relu"),
            tf.keras.layers.Dense(1, activation="sigmoid"),
        ])

    def raw_features(self, inputs):
        return [
            self.flatten(encoder(inputs[i]))
            for encoder, i in zip(self.encoders, self.used)
        ]

    def adapt_normalisation(self, inputs):
        for norm, features in zip(self.norms, self.raw_features(inputs)):
            norm.adapt(features)

    def call(self, inputs):
        features = [
            tf.clip_by_value(norm(f), -FEATURE_CLIP, FEATURE_CLIP)
            for norm, f in zip(self.norms, self.raw_features(inputs))
        ]

        x = tf.concat(features, axis=-1) if len(features) > 1 else features[0]
        return tf.squeeze(self.mlp(x), axis=-1)


def train_model(mode, train_x, val_x, y_train, y_val):
    """Train one PersLay classifier with early stopping."""
    print(f"\nTraining {mode}")

    tf.keras.utils.set_random_seed(SEED)

    model = PersLayClassifier(mode)
    model.adapt_normalisation(train_x)

    optimizer = tf.keras.optimizers.Adam(
        LEARNING_RATE,
        clipnorm=1.0,
    )
    loss_function = tf.keras.losses.BinaryCrossentropy()

    best_val_loss = float("inf")
    best_weights = None
    wait = 0

    for epoch in range(EPOCHS):
        order = np.random.permutation(len(y_train))
        batch_losses = []

        for start in range(0, len(order), BATCH_SIZE):
            batch = order[start:start + BATCH_SIZE]
            batch_x = [tf.gather(d, batch) for d in train_x]

            with tf.GradientTape() as tape:
                predictions = model(batch_x)
                loss = loss_function(y_train[batch], predictions)

            gradients = tape.gradient(loss, model.trainable_variables)
            optimizer.apply_gradients(
                zip(gradients, model.trainable_variables)
            )

            batch_losses.append(float(loss))

        val_loss = float(loss_function(y_val, model(val_x)))

        if epoch == 0 or (epoch + 1) % 5 == 0:
            print(
                f"Epoch {epoch + 1:03d}/{EPOCHS} | "
                f"Train loss={np.mean(batch_losses):.5f} | "
                f"Val loss={val_loss:.5f}"
            )

        if np.isfinite(val_loss) and val_loss < best_val_loss:
            best_val_loss = val_loss
            best_weights = model.get_weights()
            wait = 0
        else:
            wait += 1

            if wait >= PATIENCE:
                print(f"Early stopping at epoch {epoch + 1}")
                break

    if best_weights is None:
        raise RuntimeError("No finite validation loss.")

    model.set_weights(best_weights)
    return model


def evaluate(name, predictions, targets):
    """Calculate classification metrics and confusion matrix."""
    predicted_labels = (predictions >= 0.5).astype(int)

    metrics = np.array([
        accuracy_score(targets, predicted_labels),
        precision_score(targets, predicted_labels, zero_division=0),
        recall_score(targets, predicted_labels, zero_division=0),
        f1_score(targets, predicted_labels, zero_division=0),
        roc_auc_score(targets, predictions),
    ], dtype=np.float32)

    cm = confusion_matrix(targets, predicted_labels, labels=[0, 1])

    print(f"\n{name}")
    print(f"Accuracy:  {metrics[0]:.4f}")
    print(f"Precision: {metrics[1]:.4f}")
    print(f"Recall:    {metrics[2]:.4f}")
    print(f"F1-score:  {metrics[3]:.4f}")
    print(f"ROC-AUC:   {metrics[4]:.4f}")
    print("Confusion matrix:")
    print(cm)

    return metrics, cm


def main():
    print("Loading persistence diagrams...")

    diagrams, labels = load_data()

    print(f"Total diagrams: {len(labels)}")
    print(f"Lorenz:  {np.sum(labels == 0):.0f}")
    print(f"Rössler: {np.sum(labels == 1):.0f}")

    train_idx, val_idx, test_idx = split_data(labels)

    print(
        f"\nTrain / validation / test: "
        f"{len(train_idx)} / {len(val_idx)} / {len(test_idx)}"
    )

    train_x = select_diagrams(diagrams, train_idx)
    val_x = select_diagrams(diagrams, val_idx)
    test_x = select_diagrams(diagrams, test_idx)

    y_train = labels[train_idx]
    y_val = labels[val_idx]
    y_test = labels[test_idx]

    results = {
        "test_labels": y_test,
        "train_indices": train_idx,
        "validation_indices": val_idx,
        "test_indices": test_idx,
    }

    for mode in MODES:
        model = train_model(
            mode, train_x, val_x, y_train, y_val
        )

        predictions = model(test_x).numpy()

        metrics, cm = evaluate(mode, predictions, y_test)

        results[f"{mode.lower()}_predictions"] = predictions
        results[f"{mode.lower()}_metrics"] = metrics
        results[f"{mode.lower()}_confusion_matrix"] = cm

    output_file = RESULTS_DIR / "perslay_classification_results.npz"
    np.savez_compressed(output_file, **results)

    print("\nClassification experiments completed.")
    print("Saved:", output_file)


if __name__ == "__main__":
    main()