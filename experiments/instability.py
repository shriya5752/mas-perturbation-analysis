from experiments.baseline import OUT, run, save, plt
from src.graphs import graphs, matrices


def main():
    OUT.mkdir(exist_ok=True)
    L = matrices(graphs()["Complete"])[2]
    fig, ax = plt.subplots(figsize=(5.5, 3.5), layout="constrained")
    for alpha, color in [(0.15, "#0072B2"), (0.22, "#D55E00")]:
        row, data = run("Complete", L, alpha, 40, f"complete_alpha_{alpha}")
        print(alpha, "predicted gain", row[4], "initial and final RMS",
              data["rms_disagreement"][[0, -1]])
        ax.semilogy(data["rms_disagreement"], "o-", ms=3, markevery=4,
                    color=color, label=fr"$\alpha={alpha}$")
    ax.set(xlabel="Synchronous step", ylabel="RMS disagreement",
           title="Complete graph · stability limit 0.20")
    ax.grid(alpha=0.2)
    ax.legend(frameon=False)
    save(fig, "instability")


if __name__ == "__main__":
    main()
