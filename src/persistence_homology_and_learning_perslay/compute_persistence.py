
"""
Compute H0 and H1 persistence diagrams for Lorenz and Rössler.

Inputs:
    data/lorenz_rho_dataset.npz
    data/rossler_c_dataset.npz

Outputs:
    data/lorenz_rho_h0_h1_direct.npz
    data/rossler_c_h0_h1_direct.npz

    results/figures/lorenz_point_clouds.png
    results/figures/lorenz_persistence_diagrams.png
    results/figures/rossler_point_clouds.png
    results/figures/rossler_persistence_diagrams.png
"""

from pathlib import Path

import gudhi as gd
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
FIGURE_DIR = ROOT / "results" / "figures"

# Persistence settings
POINTS_PER_CLOUD = 150
POINT_CLOUD_SCALE = 20.0
MAX_EDGE_LENGTH = 2.0

# Three representative trajectories
SELECTED = [0, 49, 99]


def make_point_cloud(trajectory):
    """Sample and scale a trajectory."""
    indices = np.linspace(
        0, len(trajectory) - 1,
        POINTS_PER_CLOUD,
        dtype=int,
    )
    return trajectory[indices] / POINT_CLOUD_SCALE


def compute_diagrams(point_cloud):
    """Compute finite H0 and H1 persistence intervals."""
    rips = gd.RipsComplex(
        points=point_cloud,
        max_edge_length=MAX_EDGE_LENGTH,
    )

    tree = rips.create_simplex_tree(max_dimension=2)
    tree.persistence()

    diagrams = []

    for dimension in (0, 1):
        intervals = tree.persistence_intervals_in_dimension(dimension)
        intervals = intervals[np.isfinite(intervals[:, 1])]
        diagrams.append(intervals.astype(np.float32))

    return diagrams


def save_figures(clouds, h0, h1, parameters, system, parameter_name):
    """Save representative point clouds and persistence diagrams."""
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    # Point clouds
    fig = plt.figure(figsize=(12, 4))

    for position, index in enumerate(SELECTED, 1):
        ax = fig.add_subplot(1, 3, position, projection="3d")
        ax.scatter(*clouds[index].T, s=5)

        ax.set_title(f"{parameter_name} = {parameters[index]:.2f}")
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_zlabel("z")

    fig.tight_layout()
    fig.savefig(FIGURE_DIR / f"{system}_point_clouds.png", dpi=200)
    plt.close(fig)

    # Persistence diagrams
    fig, axes = plt.subplots(2, 3, figsize=(12, 7))

    for column, index in enumerate(SELECTED):
        for row, diagrams in enumerate((h0, h1)):
            ax = axes[row, column]
            diagram = diagrams[index]

            if len(diagram):
                ax.scatter(*diagram.T, s=8)

            ax.plot(
                [0, MAX_EDGE_LENGTH],
                [0, MAX_EDGE_LENGTH],
                "k--",
                linewidth=0.8,
            )

            label = f"H{row}"
            ax.set(
                xlim=(0, MAX_EDGE_LENGTH),
                ylim=(0, MAX_EDGE_LENGTH),
                xlabel="Birth",
                ylabel="Death",
                title=f"{label}, {parameter_name}={parameters[index]:.2f}",
            )

    fig.tight_layout()
    fig.savefig(
        FIGURE_DIR / f"{system}_persistence_diagrams.png",
        dpi=200,
    )
    plt.close(fig)


def process_system(input_file, output_file, system, parameter_name):
    """Compute persistence diagrams for one dynamical system."""
    with np.load(input_file) as data:
        trajectories = data["trajectories"]
        parameters = data[parameter_name]

    h0, h1 = [], []
    clouds = {}

    print(f"\nProcessing {system.capitalize()}")

    for index, trajectory in enumerate(trajectories):
        cloud = make_point_cloud(trajectory)

        if index in SELECTED:
            clouds[index] = cloud

        diagram0, diagram1 = compute_diagrams(cloud)
        h0.append(diagram0)
        h1.append(diagram1)

        if (index + 1) % 10 == 0:
            print(f"Processed {index + 1}/{len(trajectories)}")

    np.savez_compressed(
        output_file,
        h0=np.array(h0, dtype=object),
        h1=np.array(h1, dtype=object),
        **{
            parameter_name: parameters,
            "pair_ids": np.arange(len(parameters), dtype=np.int32),
        },
        points_per_cloud=np.int32(POINTS_PER_CLOUD),
        point_cloud_scale=np.float32(POINT_CLOUD_SCALE),
        max_edge_length=np.float32(MAX_EDGE_LENGTH),
    )

    save_figures(clouds, h0, h1, parameters, system, parameter_name)

    print(f"Saved: {output_file}")
    print(f"Trajectories processed: {len(trajectories)}")


def main():
    process_system(
        DATA_DIR / "lorenz_rho_dataset.npz",
        DATA_DIR / "lorenz_rho_h0_h1_direct.npz",
        "lorenz",
        "rho",
    )

    process_system(
        DATA_DIR / "rossler_c_dataset.npz",
        DATA_DIR / "rossler_c_h0_h1_direct.npz",
        "rossler",
        "c",
    )

    print("\nPersistence computation completed.")


if __name__ == "__main__":
    main()