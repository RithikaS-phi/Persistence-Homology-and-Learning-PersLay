
"""
Generate Lorenz trajectories with varying rho.

Outputs:
    data/lorenz_rho_dataset.npz
    results/figures/lorenz_3d_attractors.png
    results/figures/lorenz_time_evolution.png
"""

from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
FIGURE_DIR = PROJECT_ROOT / "results" / "figures"

OUTPUT_FILE = DATA_DIR / "lorenz_rho_dataset.npz"

SIGMA, BETA = 10.0, 8.0 / 3.0
RHO_VALUES = np.linspace(26.0, 40.0, 100)

INITIAL_CONDITIONS = np.array([
    [1.0, 1.0, 1.0],
    [-8.0, 8.0, 27.0],
    [5.0, 5.0, 5.0],
])

DT, T_END, TRANSIENT = 0.01, 60.0, 20.0


def lorenz_rhs(_t, state, rho):
    x, y, z = state
    return [SIGMA * (y - x), x * (rho - z) - y, x * y - BETA * z]


def simulate(ic, rho, t_eval):
    sol = solve_ivp(
        lorenz_rhs, (0, T_END), ic, args=(rho,), t_eval=t_eval,
        method="DOP853", rtol=1e-9, atol=1e-11,
    )
    if not sol.success:
        raise RuntimeError(sol.message)
    return sol.y.T


def save_figures(trajectories, time):
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    # 3D attractors: low, middle, and high rho
    fig = plt.figure(figsize=(12, 4))
    for j, i in enumerate([0, 49, 99], 1):
        ax = fig.add_subplot(1, 3, j, projection="3d")
        trajectory = trajectories[i * 3]
        ax.plot(*trajectory.T, linewidth=0.4)
        ax.set_title(f"rho = {RHO_VALUES[i]:.2f}")
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_zlabel("z")
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "lorenz_3d_attractors.png", dpi=200)
    plt.close(fig)

    # Time evolution for the middle rho
    trajectory = trajectories[49 * 3]
    fig, axes = plt.subplots(3, 1, figsize=(10, 6), sharex=True)
    for i, ax in enumerate(axes):
        ax.plot(time, trajectory[:, i], linewidth=0.6)
        ax.set_ylabel(["x", "y", "z"][i])
        ax.grid(alpha=0.3)
    axes[-1].set_xlabel("Time")
    fig.suptitle(f"Lorenz time evolution (rho = {RHO_VALUES[49]:.2f})")
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "lorenz_time_evolution.png", dpi=200)
    plt.close(fig)


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    t_eval = np.arange(0.0, T_END + DT / 2, DT)
    keep = t_eval >= TRANSIENT

    trajectories, rho_labels, pair_ids, initial_conditions = [], [], [], []

    for pair_id, rho in enumerate(RHO_VALUES):
        for ic in INITIAL_CONDITIONS:
            trajectories.append(simulate(ic, rho, t_eval)[keep])
            rho_labels.append(rho)
            pair_ids.append(pair_id)
            initial_conditions.append(ic)

    trajectories = np.stack(trajectories).astype(np.float32)

    np.savez_compressed(
        OUTPUT_FILE,
        trajectories=trajectories,
        rho=np.asarray(rho_labels, dtype=np.float32),
        pair_ids=np.asarray(pair_ids, dtype=np.int32),
        trajectory_ids=np.arange(len(trajectories), dtype=np.int32),
        initial_conditions=np.asarray(initial_conditions, dtype=np.float32),
        rho_values=RHO_VALUES.astype(np.float32),
        time=t_eval[keep].astype(np.float32),
        sigma=np.float32(SIGMA),
        beta=np.float32(BETA),
        dt=np.float32(DT),
        transient=np.float32(TRANSIENT),
    )

    save_figures(trajectories, t_eval[keep])

    print(f"Saved dataset: {OUTPUT_FILE}")
    print(f"Trajectories: {trajectories.shape}")
    print(f"Figures: {FIGURE_DIR}")


if __name__ == "__main__":
    main()
