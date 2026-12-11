
"""
Compute H0 and H1 persistence diagrams for Lorenz and Rössler.

Input:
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
import numpy as np
import matplotlib.pyplot as plt


# Paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
FIGURE_DIR = PROJECT_ROOT / "results" / "figures"


# Persistence settings
POINTS_PER_CLOUD = 150
POINT_CLOUD_SCALE = 20.0
MAX_EDGE_LENGTH = 2.0

# Three representative trajectories
SELECTED = [0, 49, 99]


def make_point_cloud(trajectory):
    """Sample a trajectory and scale its coordinates."""

    indices = np.linspace(
        0,
        len(trajectory) - 1,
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

    h0 = tree.persistence_intervals_in_dimension(0)
    h1 = tree.persistence_intervals_in_dimension(1)

    # Remove intervals with infinite death times
    h0 = h0[np.isfinite(h0[:, 1])].astype(np.float32)
    h1 = h1[np.isfinite(h1[:, 1])].astype(np.float32)

    return h0, h1


def save_figures(clouds, h0, h1, parameter, system, parameter_name):
    """Save point-cloud and persistence-diagram figures."""

    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    # Plot point clouds
    fig = plt.figure(figsize=(12, 4))

    for j, i in enumerate(SELECTED):
        ax = fig.add_subplot(1, 3, j + 1, projection="3d")

        ax.scatter(*clouds[i].T, s=5)

        ax.set_title(f"{parameter_name} = {parameter[i]:.2f}")
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_zlabel("z")

    fig.tight_layout()
    fig.savefig(FIGURE_DIR / f"{system}_point_clouds.png", dpi=200)
    plt.close(fig)

    # Plot H0 and H1 persistence diagrams
    fig, axes = plt.subplots(2, 3, figsize=(12, 7))

    for j, i in enumerate(SELECTED):

        for row, diagrams, label in [
            (0, h0, "H0"),
            (1, h1, "H1"),
        ]:

            ax = axes[row, j]

            if len(diagrams[i]) > 0:
                ax.scatter(*diagrams[i].T, s=8)

            ax.plot(
                [0, MAX_EDGE_LENGTH],
                [0, MAX_EDGE_LENGTH],
                "k--",
                linewidth=0.8,
            )

            ax.set(
                xlim=(0, MAX_EDGE_LENGTH),
                ylim=(0, MAX_EDGE_LENGTH),
                xlabel="Birth",
                ylabel="Death",
                title=f"{label}, {parameter_name}={parameter[i]:.2f}",
            )

    fig.tight_layout()
    fig.savefig(
        FIGURE_DIR / f"{system}_persistence_diagrams.png",
        dpi=200,
    )
    plt.close(fig)


def process_system(
    input_file,
    output_file,
    system,
    parameter_name,
):
    """Generate persistence diagrams for one dynamical system."""

    data = np.load(input_file)

    trajectories = data["trajectories"]
    parameter = data[parameter_name]

    h0_diagrams = []
    h1_diagrams = []
    selected_clouds = {}

    print(f"\nProcessing {system.capitalize()}")

    for i, trajectory in enumerate(trajectories):

        cloud = make_point_cloud(trajectory)

        if i in SELECTED:
            selected_clouds[i] = cloud

        h0, h1 = compute_diagrams(cloud)

        h0_diagrams.append(h0)
        h1_diagrams.append(h1)

        if (i + 1) % 10 == 0:
            print(f"Processed {i + 1}/{len(trajectories)}")

    # Save persistence diagrams and metadata
    np.savez_compressed(
        output_file,
        h0=np.array(h0_diagrams, dtype=object),
        h1=np.array(h1_diagrams, dtype=object),
        **{
            parameter_name: parameter,
            "pair_ids": data["pair_ids"],
            "trajectory_ids": data["trajectory_ids"],
        },
        points_per_cloud=np.int32(POINTS_PER_CLOUD),
        point_cloud_scale=np.float32(POINT_CLOUD_SCALE),
        max_edge_length=np.float32(MAX_EDGE_LENGTH),
        embedding="direct_3d_xyz",
    )

    save_figures(
        selected_clouds,
        h0_diagrams,
        h1_diagrams,
        parameter,
        system,
        parameter_name,
    )

    print(f"Saved diagrams: {output_file}")
    print(f"Trajectories processed: {len(trajectories)}")


def main():

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    # Lorenz
    process_system(
        input_file=DATA_DIR / "lorenz_rho_dataset.npz",
        output_file=DATA_DIR / "lorenz_rho_h0_h1_direct.npz",
        system="lorenz",
        parameter_name="rho",
    )

    # Rössler
    process_system(
        input_file=DATA_DIR / "rossler_c_dataset.npz",
        output_file=DATA_DIR / "rossler_c_h0_h1_direct.npz",
        system="rossler",
        parameter_name="c",
    )

    print("\nAll persistence diagrams generated successfully.")


if __name__ == "__main__":
    main()
