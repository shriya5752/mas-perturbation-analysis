import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.consensus import convergence_time, metrics, simulate
from src.graphs import graphs, matrices, spectrum

OUT = Path(__file__).resolve().parents[1] / "results"
X0 = np.random.default_rng(42).standard_normal(10)
TOL = 1e-6


def run(name, L, alpha, steps, stem):
    states = simulate(L, X0, alpha, steps)
    data = metrics(L, states)
    headers = ["step", *data, *[f"x{i}" for i in range(len(X0))]]
    np.savetxt(OUT / f"{stem}.csv",
               np.column_stack([np.arange(steps + 1), *data.values(), states]),
               delimiter=",", header=",".join(headers), comments="", fmt="%.17g")
    gap, largest, rho = spectrum(L, alpha)
    target = data["target_rms"]
    row = [name, alpha, gap, largest, rho, convergence_time(target, TOL),
           target[-1], max(data["mean_error"]), data["objective"][-1]]
    return row, data


def save(fig, stem):
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{stem}.{ext}", dpi=350, bbox_inches="tight")
    plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True)
    rows = []
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), layout="constrained")
    for (name, graph), color, style in zip(graphs().items(),
            ["#0072B2", "#D55E00", "#009E73", "#882255", "#7353BA"],
            ["-", "-", "--", ":", "-."]):
        stem = name.lower().replace(" ", "_")
        row, data = run(name, matrices(graph)[2], 0.15, 1000, stem)
        rows.append(row)
        for ax, key in zip(axes, ["target_rms", "objective"]):
            y = data[key]
            ax.semilogy(np.where(y >= 1e-28, y, np.nan), style, color=color,
                        label=name, linewidth=1.8)
    axes[0].axhline(TOL, color="0.4", lw=1, ls=":")
    axes[0].set(ylabel="RMS error from initial average", ylim=(1e-9, 2))
    axes[1].set(ylabel="Graph objective  $f(x)$", ylim=(1e-18, 100))
    for ax in axes:
        ax.set(xlabel="Synchronous step", xlim=(0, 1000))
        ax.grid(alpha=0.2)
    axes[1].legend(frameon=False, fontsize=9)
    save(fig, "baseline")
    with (OUT / "summary.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["graph", "alpha", "lambda2", "lambda_max", "rho",
                         "first_step_le_1e-6", "final_target_rms",
                         "max_mean_error", "final_objective"])
        writer.writerows(rows)


if __name__ == "__main__":
    main()
