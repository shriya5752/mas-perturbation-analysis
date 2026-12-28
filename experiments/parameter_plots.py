import csv
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from experiments.parameters import OUT, R, SEEDS
from src.graphs import graphs


def summarize():
    groups = defaultdict(list)
    with (OUT / "runs.csv").open() as file:
        for row in csv.DictReader(file):
            key = row["graph"], row["controller"], row["role"], float(row["r"])
            groups[key].append(row)
    assert len(groups) == 126
    stats = {}
    with (OUT / "summary.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["graph", "controller", "role", "r", "metric", "mean", "sd"])
        for key, rows in groups.items():
            assert [int(r["seed"]) for r in rows] == SEEDS
            stats[key] = {}
            for metric in list(rows[0])[6:]:
                a = np.array([float(row[metric]) for row in rows])
                assert np.isfinite(a).all()
                stats[key][metric] = a.mean(), a.std(ddof=1)
                writer.writerow([*key, metric, *stats[key][metric]])
    return stats


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=320)
    plt.close(fig)


def main():
    stats = summarize()
    colors = ["#0072B2", "#D55E00", "#009E73", "#882255", "#7353BA"]
    r = np.array(R[1:])
    for name, metrics in [
        ("behavior", [("trajectory", "Trajectory RMSE"), ("projected", "Disagreement change · RMS"),
                      ("extra_drift", "Additional mean drift")]),
        ("sensitivity", [("trajectory", "Actual vs linear prediction"),
                         ("taylor", "Trajectory Taylor error"), ("action_error", "Action Taylor error")])]:
        fig, axes = plt.subplots(2, 3, figsize=(11, 6.3), layout="constrained")
        for row, mode in zip(axes, ("raw", "corrected")):
            for ax, (metric, label) in zip(row, metrics):
                for graph, color in zip(graphs(), colors):
                    points = [stats[graph, mode, "all", x] for x in r]
                    ax.loglog(r, [p[metric][0] for p in points], "o-", color=color,
                              ms=3, label=graph)
                    if name == "sensitivity" and metric == "trajectory":
                        ax.loglog(r, [p["linear"][0] for p in points], "--", color=color)
                ax.set_title(label, fontsize=10)
                ax.grid(alpha=.2)
            row[0].set_ylabel("Unconstrained" if mode == "raw" else "Corrected")
        for ax in axes[-1]:
            ax.set_xlabel("Relative perturbation r")
        axes[0, 0].legend(fontsize=7, frameon=False)
        if name == "sensitivity":
            fig.suptitle("Solid curves show measurements and dashed curves show linear predictions")
        save(fig, name)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for ax, mode in zip(axes, ("raw", "corrected")):
        for j, x in enumerate([.001, .01, .1]):
            values = [stats[g, mode, "all", x]["final_d"] for g in graphs()]
            mean, sd = np.array(values).T
            ax.errorbar(np.arange(5)+.16*(j-1), mean, yerr=sd, fmt="o",
                        capsize=3, color=colors[j], label=f"r = {x}")
        ax.set_xticks(range(5), graphs().keys(), rotation=20)
        ax.set_title("Unconstrained" if mode == "raw" else "Corrected")
        ax.set_ylabel("Final disagreement (mean ± SD)")
        ax.grid(axis="y", alpha=.2)
        ax.legend(fontsize=8)
    save(fig, "topology")


if __name__ == "__main__":
    main()
