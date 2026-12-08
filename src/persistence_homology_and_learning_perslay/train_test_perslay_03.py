"""
PersLay regression: predict Lorenz rho from direct 3D persistence diagrams.

Experiments: H0 only, H1 only, H0 + H1 (BOTH).

Input:  data/lorenz_rho_h0_h1_direct.npz
Output: data/perslay_direct_results.npz
        data/perslay_direct_weights_{h0,h1,both}.npz
"""

from pathlib import Path

import gudhi.tensorflow.perslay as prsl
import numpy as np
import tensorflow as tf
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

# ============================================================
# Configuration
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
INPUT_FILE = DATA_DIR / "lorenz_rho_h0_h1_direct.npz"
RESULT_FILE = DATA_DIR / "perslay_direct_results.npz"

SEED = 42
IMAGE_SIZE = (16, 16)
VARIANCE = 0.01
DIAGRAM_BOUNDS = (0.6, 2.0)   # birth/death range for (H0, H1)

BATCH_SIZE = 64
LEARNING_RATE = 1e-3
EPOCHS = 50
PATIENCE = 10
FEATURE_CLIP = 10.0           # limits extreme standardised features (mostly H1)

# Which diagram types each experiment uses: 0 = H0, 1 = H1
MODES = {"H0": [0], "H1": [1], "BOTH": [0, 1]}

tf.keras.utils.set_random_seed(SEED)


# ============================================================
# Data
# ============================================================

def make_ragged(diagrams):
    return tf.ragged.constant(
        [d.tolist() for d in diagrams], ragged_rank=1, dtype=tf.float32
    )


data = np.load(INPUT_FILE, allow_pickle=True)
diagrams = [
    make_ragged([np.asarray(d, dtype=np.float32).reshape(-1, 2) for d in data[key]])
    for key in ("h0", "h1")
]
rho = data["rho"].astype(np.float32)
pair_ids = np.asarray(data["pair_ids"])
print("Diagrams:", len(rho), "| unique rho:", len(np.unique(rho)))

# Split by rho value (pair id) so that all trajectories of one rho
# land in the same split and nothing leaks between train/val/test.
groups = np.unique(pair_ids)
train_groups, test_groups = train_test_split(groups, test_size=0.20, random_state=SEED)
train_groups, val_groups = train_test_split(train_groups, test_size=0.20, random_state=SEED)

train_idx, val_idx, test_idx = (
    np.where(np.isin(pair_ids, g))[0] for g in (train_groups, val_groups, test_groups)
)
print(f"Train/val/test trajectories: {len(train_idx)}/{len(val_idx)}/{len(test_idx)}")

# Standardise the target using training statistics only.
rho_mean, rho_std = rho[train_idx].mean(), rho[train_idx].std()
y_train = (rho[train_idx] - rho_mean) / rho_std
y_val = (rho[val_idx] - rho_mean) / rho_std
y_test = rho[test_idx]


def select(indices):
    """Return the (H0, H1) diagrams for the given trajectory indices."""
    return [tf.gather(d, indices) for d in diagrams]


train_x, val_x, test_x = select(train_idx), select(val_idx), select(test_idx)


# ============================================================
# Model
# ============================================================

def make_encoder(bound):
    """PersLay layer: Gaussian-image embedding of a diagram, summed over points."""
    return prsl.Perslay(
        phi=prsl.GaussianPerslayPhi(
            image_size=IMAGE_SIZE,
            image_bnds=((0.0, bound), (0.0, bound)),
            variance=VARIANCE,
        ),
        weight=prsl.PowerPerslayWeight(constant=1.0, power=1.0),
        perm_op=tf.math.reduce_sum,
        rho=tf.keras.layers.Activation("linear"),
    )


class LorenzPersLay(tf.keras.Model):
    def __init__(self, mode):
        super().__init__()
        self.used = MODES[mode]
        self.encoders = [make_encoder(DIAGRAM_BOUNDS[i]) for i in self.used]
        self.norms = [tf.keras.layers.Normalization(axis=-1) for _ in self.used]
        self.flatten = tf.keras.layers.Flatten()
        self.mlp = tf.keras.Sequential([
            tf.keras.layers.Dense(32, activation="relu"),
            tf.keras.layers.Dense(16, activation="relu"),
            tf.keras.layers.Dense(1),
        ])

    def raw_features(self, inputs):
        """Un-normalised PersLay features, one array per diagram type used."""
        return [
            self.flatten(encoder(inputs[i]))
            for encoder, i in zip(self.encoders, self.used)
        ]

    def adapt_normalisation(self, inputs):
        for norm, features in zip(self.norms, self.raw_features(inputs)):
            norm.adapt(features)

    def call(self, inputs, training=False):
        features = [
            tf.clip_by_value(norm(f), -FEATURE_CLIP, FEATURE_CLIP)
            for norm, f in zip(self.norms, self.raw_features(inputs))
        ]
        x = tf.concat(features, axis=-1) if len(features) > 1 else features[0]
        return tf.squeeze(self.mlp(x), axis=-1)


# ============================================================
# Training
# ============================================================

def train_model(mode):
    print(f"\n{'=' * 60}\nTRAINING PERSLAY: {mode}\n{'=' * 60}")
    tf.keras.utils.set_random_seed(SEED)  # every experiment starts reproducibly

    model = LorenzPersLay(mode)
    model.adapt_normalisation(train_x)  # normalisation fitted on training data only
    optimizer = tf.keras.optimizers.Adam(LEARNING_RATE, clipnorm=1.0)
    mse = tf.keras.losses.MeanSquaredError()

    best_val_loss, best_weights, wait = float("inf"), None, 0

    for epoch in range(EPOCHS):
        order = np.random.permutation(len(train_idx))
        batch_losses = []

        for start in range(0, len(order), BATCH_SIZE):
            batch = order[start:start + BATCH_SIZE]
            batch_x = [tf.gather(d, batch) for d in train_x]
            with tf.GradientTape() as tape:
                loss = mse(y_train[batch], model(batch_x, training=True))
            grads = tape.gradient(loss, model.trainable_variables)
            optimizer.apply_gradients(zip(grads, model.trainable_variables))
            batch_losses.append(float(loss))

        val_loss = float(mse(y_val, model(val_x)))

        if epoch == 0 or (epoch + 1) % 5 == 0:
            print(f"Epoch {epoch + 1:03d}/{EPOCHS} | "
                  f"train MSE={np.mean(batch_losses):.5f} | val MSE={val_loss:.5f}")

        # Early stopping on validation loss
        if np.isfinite(val_loss) and val_loss < best_val_loss:
            best_val_loss, best_weights, wait = val_loss, model.get_weights(), 0
        else:
            wait += 1
            if wait >= PATIENCE:
                print("Early stopping at epoch", epoch + 1)
                break

    if best_weights is None:
        raise RuntimeError(f"{mode}: no finite validation loss during training.")
    model.set_weights(best_weights)

    weight_file = DATA_DIR / f"perslay_direct_weights_{mode.lower()}.npz"
    np.savez(weight_file, *model.get_weights())

    # Predictions back in original rho units
    predictions = model(test_x).numpy() * rho_std + rho_mean
    if not np.all(np.isfinite(predictions)):
        raise RuntimeError(f"{mode}: test predictions contain NaN or Inf.")
    return predictions


def evaluate(name, predictions):
    mae = mean_absolute_error(y_test, predictions)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))
    r2 = r2_score(y_test, predictions)
    print(f"{name}: MAE={mae:.4f}  RMSE={rmse:.4f}  R2={r2:.4f}")
    return np.array([mae, rmse, r2], dtype=np.float32)


# ============================================================
# Run experiments
# ============================================================

predictions = {mode: train_model(mode) for mode in MODES}
metrics = {mode: evaluate(f"PersLay {mode}", p) for mode, p in predictions.items()}

baseline_predictions = np.full(len(test_idx), rho_mean, dtype=np.float32)
baseline_metrics = evaluate("Training-mean baseline", baseline_predictions)

# ============================================================
# Save and summarise
# ============================================================

results = {
    "test_rho": y_test,
    "test_pair_ids": pair_ids[test_idx],
    "baseline_predictions": baseline_predictions,
    "baseline_metrics": baseline_metrics,
    "rho_mean": np.float32(rho_mean),
    "rho_std": np.float32(rho_std),
    "train_pair_ids": train_groups,
    "validation_pair_ids": val_groups,
    "test_group_ids": test_groups,
}
for mode in MODES:
    results[f"{mode.lower()}_predictions"] = predictions[mode]
    results[f"{mode.lower()}_metrics"] = metrics[mode]
np.savez_compressed(RESULT_FILE, **results)

print(f"\n{'Model':<10}{'MAE':>10}{'RMSE':>10}{'R2':>10}")
for name, m in {**metrics, "BASELINE": baseline_metrics}.items():
    print(f"{name:<10}{m[0]:>10.4f}{m[1]:>10.4f}{m[2]:>10.4f}")
print("\nSaved", RESULT_FILE)
