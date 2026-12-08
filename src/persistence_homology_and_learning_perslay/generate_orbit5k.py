
from pathlib import Path

import numpy as np
from gudhi import AlphaComplex


# ORBIT5K settings
R_VALUES = [2.5, 3.5, 4.0, 4.1, 4.3]
ORBITS_PER_CLASS = 1000
POINTS_PER_ORBIT = 1000
SEED = 42

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)


def generate_orbit(r, rng):
    """Generate one orbit of the ORBIT5K dynamical system."""
    points = np.zeros((POINTS_PER_ORBIT, 2), dtype=np.float64)
    points[0] = rng.random(2)

    for i in range(1, POINTS_PER_ORBIT):
        x, y = points[i - 1]

        x_next = (x + r * y * (1 - y)) % 1
        y_next = (y + r * x_next * (1 - x_next)) % 1

        points[i] = [x_next, y_next]

    return points


def compute_diagram(points, dimension):
    """Return finite Alpha Complex intervals as raw squared birth/death."""
    simplex_tree = AlphaComplex(points=points).create_simplex_tree()
    simplex_tree.persistence()

    diagram = simplex_tree.persistence_intervals_in_dimension(dimension)
    diagram = diagram[np.isfinite(diagram).all(axis=1)]

    return diagram.astype(np.float32)


def pad_diagrams(diagrams):
    """Pad diagrams to a common size and return their original lengths."""
    lengths = np.array([len(d) for d in diagrams], dtype=np.int32)
    max_points = max(1, int(lengths.max()))

    padded = np.zeros(
        (len(diagrams), max_points, 2),
        dtype=np.float32,
    )

    for i, diagram in enumerate(diagrams):
        padded[i, :len(diagram)] = diagram

    return padded, lengths


def main():
    rng = np.random.default_rng(SEED)

    h0_diagrams = []
    h1_diagrams = []
    labels = []

    total = len(R_VALUES) * ORBITS_PER_CLASS

    for class_id, r in enumerate(R_VALUES):
        print(f"\nGenerating orbits for r = {r}")

        for j in range(ORBITS_PER_CLASS):
            points = generate_orbit(r, rng)

            h0_diagrams.append(compute_diagram(points, 0))
            h1_diagrams.append(compute_diagram(points, 1))
            labels.append(class_id)

            count = class_id * ORBITS_PER_CLASS + j + 1
            if count % 100 == 0:
                print(f"Processed {count}/{total}")

    # Pad H0 and H1 independently.
    D0, n0 = pad_diagrams(h0_diagrams)
    D1, n1 = pad_diagrams(h1_diagrams)

    output_file = DATA_DIR / "orbit5k_diagrams.npz"

    np.savez_compressed(
        output_file,
        D0=D0,
        D1=D1,
        n0=n0,
        n1=n1,
        y=np.asarray(labels, dtype=np.int32),
    )

    print("\nORBIT5K generation completed.")
    print("H0 shape:", D0.shape)
    print("H1 shape:", D1.shape)
    print("Saved to:", output_file)


if __name__ == "__main__":
    main()
