
"""
Train PersLay regression models for Lorenz and Rössler.

Lorenz:  predict rho
Rössler: predict c

Experiments:
    H0 only
    H1 only
    H0 + H1 (BOTH)

Inputs:
    data/lorenz_rho_h0_h1_direct.npz
    data/rossler_c_h0_h1_direct.npz

Outputs:
    data/perslay_lorenz_results.npz
    data/perslay_rossler_results.npz

    data/perslay_lorenz_weights_{h0,h1,both}.npz
    data/perslay_rossler_weights_{h0,h1,both}.npz
"""

from pathlib import Path

import gudhi.tensorflow.perslay as prsl
import numpy as np
import tensorflow as tf

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import train_test_split


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"

SEED = 42

IMAGE_SIZE = (16, 16)
VARIANCE = 0.01

# Diagram bounds for H0 and H1, respectively
DIAGRAM_BOUNDS = (0.6, 2.0)

BATCH_SIZE = 64
LEARNING_RATE = 1e-3
EPOCHS = 50
PATIENCE = 10

FEATURE_CLIP = 10.0

# 0 = H0, 1 = H1
MODES = {
    "H0": [0],
    "H1": [1],
    "BOTH": [0, 1],
}

tf.keras.utils.set_random_seed(SEED)


def make_ragged(diagrams):
    """Convert persistence diagrams into TensorFlow ragged tensors."""

    return tf.ragged.constant(
        [d.tolist() for d in diagrams],
        ragged_rank=1,
        dtype=tf.float32,
    )


def load_data(input_file, target_name):

    data = np.load(input_file, allow_pickle=True)

    diagrams = [
        make_ragged([
            np.asarray(d, dtype=np.float32).reshape(-1, 2)
            for d in data[key]
        ])
        for key in ("h0", "h1")
    ]

    target = data[target_name].astype(np.float32)
    pair_ids = np.asarray(data["pair_ids"])

    return diagrams, target, pair_ids


def split_data(target, pair_ids):

    # Split by parameter value, not by individual trajectory.
    groups = np.unique(pair_ids)

    train_groups, test_groups = train_test_split(
        groups,
        test_size=0.20,
        random_state=SEED,
    )

    train_groups, val_groups = train_test_split(
        train_groups,
        test_size=0.20,
        random_state=SEED,
    )

    train_idx, val_idx, test_idx = (
        np.where(np.isin(pair_ids, group))[0]
        for group in (train_groups, val_groups, test_groups)
    )

    # Standardise target using training data only.
    target_mean = target[train_idx].mean()
    target_std = target[train_idx].std()

    if target_std == 0:
        raise ValueError("Target has zero standard deviation.")

    y_train = (target[train_idx] - target_mean) / target_std
    y_val = (target[val_idx] - target_mean) / target_std

    y_test = target[test_idx]

    return (
        train_idx,
        val_idx,
        test_idx,
        train_groups,
        val_groups,
        test_groups,
        target_mean,
        target_std,
        y_train,
        y_val,
        y_test,
    )


def select_diagrams(diagrams, indices):
    return [tf.gather(d, indices) for d in diagrams]


def make_encoder(bound):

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


class PersLayRegressor(tf.keras.Model):

    def __init__(self, mode):

        super().__init__()

        self.used = MODES[mode]

        self.encoders = [
            make_encoder(DIAGRAM_BOUNDS[i])
            for i in self.used
        ]

        self.norms = [
            tf.keras.layers.Normalization(axis=-1)
            for _ in self.used
        ]

        self.flatten = tf.keras.layers.Flatten()

        self.mlp = tf.keras.Sequential([
            tf.keras.layers.Dense(32, activation="relu"),
            tf.keras.layers.Dense(16, activation="relu"),
            tf.keras.layers.Dense(1),
        ])

    def raw_features(self, inputs):

        return [
            self.flatten(encoder(inputs[i]))
            for encoder, i in zip(self.encoders, self.used)
        ]

    def adapt_normalisation(self, inputs):

        for norm, features in zip(
            self.norms,
            self.raw_features(inputs),
        ):
            norm.adapt(features)

    def call(self, inputs, training=False):

        features = [
            tf.clip_by_value(
                norm(f),
                -FEATURE_CLIP,
                FEATURE_CLIP,
            )
            for norm, f in zip(
                self.norms,
                self.raw_features(inputs),
            )
        ]

        x = (
            tf.concat(features, axis=-1)
            if len(features) > 1
            else features[0]
        )

        return tf.squeeze(self.mlp(x), axis=-1)


def train_model(
    mode,
    train_x,
    val_x,
    y_train,
    y_val,
    train_size,
    weight_file,
):

    print(f"\nTraining PersLay: {mode}")

    tf.keras.utils.set_random_seed(SEED)

    model = PersLayRegressor(mode)

    # Fit feature normalization using training data only.
    model.adapt_normalisation(train_x)

    optimizer = tf.keras.optimizers.Adam(
        LEARNING_RATE,
        clipnorm=1.0,
    )

    mse = tf.keras.losses.MeanSquaredError()

    best_val_loss = float("inf")
    best_weights = None
    wait = 0

    for epoch in range(EPOCHS):

        order = np.random.permutation(train_size)
        batch_losses = []

        for start in range(0, len(order), BATCH_SIZE):

            batch = order[start:start + BATCH_SIZE]

            batch_x = [
                tf.gather(d, batch)
                for d in train_x
            ]

            with tf.GradientTape() as tape:

                predictions = model(batch_x, training=True)
                loss = mse(y_train[batch], predictions)

            gradients = tape.gradient(
                loss,
                model.trainable_variables,
            )

            optimizer.apply_gradients(
                zip(gradients, model.trainable_variables)
            )

            batch_losses.append(float(loss))

        val_loss = float(mse(y_val, model(val_x)))

        if epoch == 0 or (epoch + 1) % 5 == 0:

            print(
                f"Epoch {epoch + 1:03d}/{EPOCHS} | "
                f"Train MSE={np.mean(batch_losses):.5f} | "
                f"Val MSE={val_loss:.5f}"
            )

        # Early stopping
        if np.isfinite(val_loss) and val_loss < best_val_loss:

            best_val_loss = val_loss
            best_weights = model.get_weights()
            wait = 0

        else:

            wait += 1

            if wait >= PATIENCE:
                print("Early stopping at epoch", epoch + 1)
                break

    if best_weights is None:
        raise RuntimeError(
            f"{mode}: no finite validation loss during training."
        )

    model.set_weights(best_weights)

    np.savez(weight_file, *model.get_weights())

    return model


def evaluate(name, predictions, targets):

    mae = mean_absolute_error(targets, predictions)

    rmse = np.sqrt(
        mean_squared_error(targets, predictions)
    )

    r2 = r2_score(targets, predictions)

    print(
        f"{name}: "
        f"MAE={mae:.4f} | "
        f"RMSE={rmse:.4f} | "
        f"R2={r2:.4f}"
    )

    return np.array([mae, rmse, r2], dtype=np.float32)


def run_experiment(system, target_name):

    print("\n" + "=" * 60)
    print(f"EXPERIMENT: {system.upper()}")
    print("=" * 60)

    input_file = DATA_DIR / f"{system}_{target_name}_h0_h1_direct.npz"
    result_file = DATA_DIR / f"perslay_{system}_results.npz"

    diagrams, target, pair_ids = load_data(
        input_file,
        target_name,
    )

    print(
        f"Trajectories: {len(target)} | "
        f"Unique parameter values: {len(np.unique(target))}"
    )

    (
        train_idx,
        val_idx,
        test_idx,
        train_groups,
        val_groups,
        test_groups,
        target_mean,
        target_std,
        y_train,
        y_val,
        y_test,
    ) = split_data(target, pair_ids)

    print(
        f"Train/validation/test trajectories: "
        f"{len(train_idx)}/{len(val_idx)}/{len(test_idx)}"
    )

    train_x = select_diagrams(diagrams, train_idx)
    val_x = select_diagrams(diagrams, val_idx)
    test_x = select_diagrams(diagrams, test_idx)

    predictions = {}
    metrics = {}

    # Train H0, H1 and BOTH models
    for mode in MODES:

        weight_file = (
            DATA_DIR
            / f"perslay_{system}_weights_{mode.lower()}.npz"
        )

        model = train_model(
            mode,
            train_x,
            val_x,
            y_train,
            y_val,
            len(train_idx),
            weight_file,
        )

        # Convert predictions back to original parameter units.
        pred = (
            model(test_x).numpy() * target_std + target_mean
        )

        if not np.all(np.isfinite(pred)):
            raise RuntimeError(
                f"{system} {mode}: predictions contain NaN or Inf."
            )

        predictions[mode] = pred

        metrics[mode] = evaluate(
            f"{system} {mode}",
            pred,
            y_test,
        )

    # Training-mean baseline
    baseline_predictions = np.full(
        len(test_idx),
        target_mean,
        dtype=np.float32,
    )

    baseline_metrics = evaluate(
        "Training-mean baseline",
        baseline_predictions,
        y_test,
    )

    # Save results
    results = {
        f"test_{target_name}": y_test,
        "test_pair_ids": pair_ids[test_idx],
        "baseline_predictions": baseline_predictions,
        "baseline_metrics": baseline_metrics,
        "target_mean": np.float32(target_mean),
        "target_std": np.float32(target_std),
        "train_pair_ids": train_groups,
        "validation_pair_ids": val_groups,
        "test_pair_ids_unique": test_groups,
    }

    for mode in MODES:

        results[f"{mode.lower()}_predictions"] = predictions[mode]
        results[f"{mode.lower()}_metrics"] = metrics[mode]

    np.savez_compressed(result_file, **results)

    # Print summary
    print(f"\nResults for {system.upper()}")
    print(f"{'Model':<12}{'MAE':>10}{'RMSE':>10}{'R2':>10}")

    for name, metric in {
        **metrics,
        "BASELINE": baseline_metrics,
    }.items():

        print(
            f"{name:<12}"
            f"{metric[0]:>10.4f}"
            f"{metric[1]:>10.4f}"
            f"{metric[2]:>10.4f}"
        )

    print("\nSaved:", result_file)

def main():

    # Lorenz: predict rho
    run_experiment(
        system="lorenz",
        target_name="rho",
    )

    # Rössler: predict c
    run_experiment(
        system="rossler",
        target_name="c",
    )

    print("\nAll PersLay experiments completed.")


if __name__ == "__main__":
    main()
