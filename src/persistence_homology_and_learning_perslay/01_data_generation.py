
"""
Generate Lorenz and Rössler trajectories.

Lorenz:
    Vary rho while keeping sigma and beta fixed.

Rössler:
    Vary c while keeping a and b fixed.

Outputs:
    data/lorenz_rho_dataset.npz
    data/rossler_c_dataset.npz

    results/figures/lorenz_3d_attractors.png
    results/figures/lorenz_time_evolution.png
    results/figures/rossler_3d_attractors.png
    results/figures/rossler_time_evolution.png
"""

from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp


# Paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
FIGURE_DIR = PROJECT_ROOT / "results" / "figures"


# Simulation settings
DT = 0.01
T_END = 60.0
TRANSIENT = 20.0


# Lorenz parameters
SIGMA = 10.0
BETA = 8.0 / 3.0

RHO_VALUES = np.linspace(26.0, 40.0, 100)

LORENZ_INITIAL_CONDITIONS = np.array([
    [1.0, 1.0, 1.0],
])


# Rössler parameters
A = 0.2
B = 0.2

C_VALUES = np.linspace(5.0, 6.0, 100)

ROSSLER_INITIAL_CONDITIONS = np.array([
    [1.0, 1.0, 1.0],
])


# Output files
LORENZ_OUTPUT = DATA_DIR / "lorenz_rho_dataset.npz"
ROSSLER_OUTPUT = DATA_DIR / "rossler_c_dataset.npz"


# Lorenz equations
def lorenz_rhs(_t, state, rho):
    x, y, z = state

    dx = SIGMA * (y - x)
    dy = x * (rho - z) - y
    dz = x * y - BETA * z

    return [dx, dy, dz]


# Rössler equations
def rossler_rhs(_t, state, c):
    x, y, z = state

    dx = -y - z
    dy = x + A * y
    dz = B + z * (x - c)

    return [dx, dy, dz]


# Numerical integration
def simulate(equations, initial_condition, parameter, time):
    solution = solve_ivp(
        equations,
        (0, T_END),
        initial_condition,
        args=(parameter,),
        t_eval=time,
        method="DOP853",
        rtol=1e-7,
        atol=1e-9,
    )

    if not solution.success:
        raise RuntimeError(solution.message)

    return solution.y.T


# Generate trajectories for one system
def generate_trajectories(equations, parameter_values, initial_conditions, time):

    trajectories = []
    parameter_labels = []
    pair_ids = []
    initial_conditions_used = []

    keep = time >= TRANSIENT

    for pair_id, parameter in enumerate(parameter_values):

        for ic in initial_conditions:

            trajectory = simulate(equations, ic, parameter, time)

            trajectories.append(trajectory[keep])
            parameter_labels.append(parameter)
            pair_ids.append(pair_id)
            initial_conditions_used.append(ic)

    return (
        np.stack(trajectories).astype(np.float32),
        np.asarray(parameter_labels, dtype=np.float32),
        np.asarray(pair_ids, dtype=np.int32),
        np.asarray(initial_conditions_used, dtype=np.float32),
        time[keep].astype(np.float32),
    )


# Plot attractors and time evolution
def save_figures(trajectories, time, parameter_values, name, parameter_name):

    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    # Three-dimensional attractors
    fig = plt.figure(figsize=(12, 4))

    selected = [0, len(parameter_values) // 2, len(parameter_values) - 1]

    for j, i in enumerate(selected, 1):

        ax = fig.add_subplot(1, 3, j, projection="3d")

        trajectory = trajectories[i]

        ax.plot(*trajectory.T, linewidth=0.4)

        ax.set_title(f"{parameter_name} = {parameter_values[i]:.2f}")
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_zlabel("z")

    fig.tight_layout()
    fig.savefig(FIGURE_DIR / f"{name}_3d_attractors.png", dpi=200)
    plt.close(fig)

    # Time evolution for the middle parameter value
    middle = len(parameter_values) // 2
    trajectory = trajectories[middle]

    fig, axes = plt.subplots(3, 1, figsize=(10, 6), sharex=True)

    for i, ax in enumerate(axes):

        ax.plot(time, trajectory[:, i], linewidth=0.6)
        ax.set_ylabel(["x", "y", "z"][i])
        ax.grid(alpha=0.3)

    axes[-1].set_xlabel("Time")

    fig.suptitle(
        f"{name.capitalize()} time evolution "
        f"({parameter_name} = {parameter_values[middle]:.2f})"
    )

    fig.tight_layout()
    fig.savefig(FIGURE_DIR / f"{name}_time_evolution.png", dpi=200)
    plt.close(fig)


def main():

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    time = np.arange(0.0, T_END + DT / 2, DT)

    # Generate Lorenz dataset
    lorenz_data = generate_trajectories(
        lorenz_rhs,
        RHO_VALUES,
        LORENZ_INITIAL_CONDITIONS,
        time,
    )

    lorenz_trajectories, lorenz_labels, lorenz_pairs, lorenz_ics, lorenz_time = lorenz_data

    np.savez_compressed(
        LORENZ_OUTPUT,
        trajectories=lorenz_trajectories,
        rho=lorenz_labels,
        pair_ids=lorenz_pairs,
        trajectory_ids=np.arange(len(lorenz_trajectories)),
        initial_conditions=lorenz_ics,
        rho_values=RHO_VALUES.astype(np.float32),
        time=lorenz_time,
        sigma=np.float32(SIGMA),
        beta=np.float32(BETA),
        dt=np.float32(DT),
        transient=np.float32(TRANSIENT),
    )

    save_figures(
        lorenz_trajectories,
        lorenz_time,
        RHO_VALUES,
        "lorenz",
        "rho",
    )

    print("Lorenz dataset:", lorenz_trajectories.shape)

    # Generate Rössler dataset
    rossler_data = generate_trajectories(
        rossler_rhs,
        C_VALUES,
        ROSSLER_INITIAL_CONDITIONS,
        time,
    )

    rossler_trajectories, rossler_labels, rossler_pairs, rossler_ics, rossler_time = rossler_data

    np.savez_compressed(
        ROSSLER_OUTPUT,
        trajectories=rossler_trajectories,
        c=rossler_labels,
        pair_ids=rossler_pairs,
        trajectory_ids=np.arange(len(rossler_trajectories)),
        initial_conditions=rossler_ics,
        c_values=C_VALUES.astype(np.float32),
        time=rossler_time,
        a=np.float32(A),
        b=np.float32(B),
        dt=np.float32(DT),
        transient=np.float32(TRANSIENT),
    )

    save_figures(
        rossler_trajectories,
        rossler_time,
        C_VALUES,
        "rossler",
        "c",
    )

    print("Rössler dataset:", rossler_trajectories.shape)

    print("\nDatasets and figures saved successfully.")


if __name__ == "__main__":
    main()
