
"""
Generate Lorenz and Rössler trajectories.

Lorenz: vary rho; keep sigma and beta fixed.
Rössler: vary c; keep a and b fixed.

Outputs:
    data/lorenz_rho_dataset.npz
    data/rossler_c_dataset.npz
    results/figures/lorenz_3d_attractors.png
    results/figures/rossler_3d_attractors.png
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp


ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
FIGURE_DIR = ROOT / "results" / "figures"

# Simulation settings
DT = 0.01
T_END = 60.0
TRANSIENT = 20.0
TIME = np.arange(0.0, T_END + DT / 2, DT)
INITIAL_CONDITION = [1.0, 1.0, 1.0]

# Lorenz parameters
SIGMA = 10.0
BETA = 8.0 / 3.0
RHO_VALUES = np.linspace(26.0, 40.0, 100)

# Rössler parameters
A = 0.2
B = 0.2
C_VALUES = np.linspace(5.0, 6.0, 100)


def lorenz(_t, state, rho):
    x, y, z = state
    return [
        SIGMA * (y - x),
        x * (rho - z) - y,
        x * y - BETA * z,
    ]


def rossler(_t, state, c):
    x, y, z = state
    return [
        -y - z,
        x + A * y,
        B + z * (x - c),
    ]


def simulate(equations, parameter):
    solution = solve_ivp(
        equations,
        (0, T_END),
        INITIAL_CONDITION,
        args=(parameter,),
        t_eval=TIME,
        method="DOP853",
        rtol=1e-7,
        atol=1e-9,
    )

    if not solution.success:
        raise RuntimeError(solution.message)

    return solution.y[:, TIME >= TRANSIENT].T


def generate_dataset(equations, parameter_values):
    trajectories = [
        simulate(equations, parameter)
        for parameter in parameter_values
    ]

    return np.asarray(trajectories, dtype=np.float32)


def save_attractors(trajectories, parameters, name, parameter_name):
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    selected = [0, len(parameters) // 2, len(parameters) - 1]
    fig = plt.figure(figsize=(12, 4))

    for position, index in enumerate(selected, 1):
        ax = fig.add_subplot(1, 3, position, projection="3d")
        ax.plot(*trajectories[index].T, linewidth=0.4)

        ax.set_title(f"{parameter_name} = {parameters[index]:.2f}")
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_zlabel("z")

    fig.tight_layout()
    fig.savefig(FIGURE_DIR / f"{name}_3d_attractors.png", dpi=200)
    plt.close(fig)


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    # Generate Lorenz dataset
    lorenz_data = generate_dataset(lorenz, RHO_VALUES)

    np.savez_compressed(
        DATA_DIR / "lorenz_rho_dataset.npz",
        trajectories=lorenz_data,
        rho=RHO_VALUES.astype(np.float32),
        time=TIME[TIME >= TRANSIENT].astype(np.float32),
    )

    save_attractors(lorenz_data, RHO_VALUES, "lorenz", "rho")
    print("Lorenz:", lorenz_data.shape)

    # Generate Rössler dataset
    rossler_data = generate_dataset(rossler, C_VALUES)

    np.savez_compressed(
        DATA_DIR / "rossler_c_dataset.npz",
        trajectories=rossler_data,
        c=C_VALUES.astype(np.float32),
        time=TIME[TIME >= TRANSIENT].astype(np.float32),
    )

    save_attractors(rossler_data, C_VALUES, "rossler", "c")
    print("Rössler:", rossler_data.shape)

    print("Datasets and figures saved.")


if __name__ == "__main__":
    main()