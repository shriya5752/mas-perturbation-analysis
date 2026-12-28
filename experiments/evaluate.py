import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from experiments.train import ALPHA, OUT, samples
from src.consensus import convergence_time, metrics, simulate
from src.graphs import graphs, matrices
from src.neural import actions, policies, rollout

SEEDS = range(1000, 1010)
STEPS = 1000


def save_plot(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=350)
    plt.close(fig)


def summarize(rows):
    with (OUT / "runs.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    with (OUT / "summary.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["graph", "controller", "metric", "count", "mean", "sd"])
        for graph in graphs():
            for controller in ("classical", "neural"):
                group = [r for r in rows if r["graph"] == graph
                         and r["controller"] == controller]
                for key in list(group[0])[3:]:
                    v = [r[key] for r in group if r[key] is not None]
                    writer.writerow([graph, controller, key, len(v),
                                     np.mean(v) if v else "",
                                     np.std(v, ddof=1) if len(v) > 1 else ""])


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    models = policies()
    models.load_state_dict(torch.load(OUT / "policies.pt", weights_only=True))
    models.eval()
    test = samples(103, 128)
    errors = actions(models, test) - ALPHA * test
    zero = actions(models, torch.zeros(1, 10, dtype=torch.double))[0]
    print("Test RMSE", errors.square().mean().sqrt().item(), "zero mean", zero.mean().item())
    np.savetxt(OUT / "agents.csv", np.column_stack([
        np.arange(10), zero.numpy(), errors.square().mean(0).sqrt().numpy()]),
        delimiter=",", header="agent,zero_action,test_rmse", comments="", fmt="%.12g")

    loss = np.loadtxt(OUT / "loss.csv", delimiter=",", skiprows=1)
    fig, ax = plt.subplots(figsize=(6, 3.5), layout="constrained")
    for i, label in enumerate(["Training", "Validation"], 1):
        ax.semilogy(loss[:, 0], loss[:, i], label=label, ls="-" if i == 1 else "--")
    ax.set(xlabel="Adam update", ylabel="Action MSE")
    ax.legend()
    save_plot(fig, "training")

    initial = np.stack([np.random.default_rng(s).normal(size=10) for s in SEEDS])
    rows = []
    fig, axes = plt.subplots(5, 3, figsize=(11, 11), layout="constrained", sharex=True)
    keys = ["rms_disagreement", "target_rms", "mean_error"]
    for ax, title in zip(axes[0], ["RMS disagreement", "Target RMS", "Absolute mean drift"]):
        ax.set_title(title)
    for panel, (name, graph) in zip(axes, graphs().items()):
        L = matrices(graph)[2]
        ref = np.stack([simulate(L, x, ALPHA, STEPS) for x in initial])
        neural = rollout(models, L, initial, STEPS)
        panel[0].set_ylabel(name)
        folder = OUT / name.lower().replace(" ", "_")
        folder.mkdir(exist_ok=True)
        for controller, paths, color in [("classical", ref, "#0072B2"),
                                          ("neural", neural, "#D55E00")]:
            curves = []
            for seed, x, baseline in zip(SEEDS, paths, ref):
                m = metrics(L, x)
                deviation = np.sqrt(np.mean((x - baseline)**2, axis=1))
                residual = np.diff(x, axis=0) + ALPHA * (x[:-1] @ L.T)
                rows.append(dict(graph=name, controller=controller, seed=seed,
                    disagreement=m["rms_disagreement"][-1],
                    target=m["target_rms"][-1], drift=m["mean_error"][-1],
                    max_drift=m["mean_error"].max(),
                    first_hit=convergence_time(m["target_rms"]),
                    trajectory_rmse=np.sqrt(np.mean(deviation**2)),
                    action_rmse=np.sqrt(np.mean(residual**2)),
                    late_rate=(x[-1].mean()-x[-101].mean()) / 100))
                curves.append([m[k] for k in keys])
                np.savetxt(folder / f"{controller}_{seed}.csv",
                           np.column_stack([np.arange(len(x)), x, *m.values(), deviation]),
                           delimiter=",", comments="", fmt="%.16g",
                           header="step," + ",".join([f"x{i}" for i in range(10)]
                                  + list(m) + ["deviation"]))
            for ax, values in zip(panel, np.swapaxes(curves, 0, 1)):
                ax.semilogy(np.maximum(values.mean(0), 1e-16), color=color,
                            label=controller, lw=1.5)
                ax.grid(alpha=0.18)
        panel[1].axhline(1e-6, color="0.4", ls=":", lw=1)
    axes[0, 0].legend(fontsize=8)
    for ax in axes[-1]:
        ax.set_xlabel("Step")
    summarize(rows)
    save_plot(fig, "comparison")


if __name__ == "__main__":
    main()
