import csv
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from experiments.topology import OUT, MODES, SEEDS

COLORS = ["#0072B2", "#D55E00", "#009E73"]


def summarize():
    groups = defaultdict(list)
    with (OUT/"runs.csv").open() as f:
        for row in csv.DictReader(f):
            groups[row["graph"], row["case"], row["mode"]].append(row)
    results = {}
    with (OUT/"summary.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["graph", "case", "mode", "metric", "count", "mean", "sd"])
        for key, rows in groups.items():
            assert sorted(int(r["seed"]) for r in rows) == SEEDS
            results[key] = {}
            for metric in list(rows[0])[5:]:
                if metric in ("edits", "ids"):
                    continue
                a = [float(r[metric]) for r in rows if r[metric]]
                assert np.isfinite(a).all()
                mu = np.mean(a) if a else None
                sd = np.std(a, ddof=1) if len(a)>1 else None
                results[key][metric] = (mu, sd)
                w.writerow([*key, metric, len(a), mu, sd])
    return results


def save(fig, stem):
    for ext in ["pdf", "png"]:
        fig.savefig(OUT/f"{stem}.{ext}", dpi=320)
    plt.close(fig)


def main():
    stats = summarize()
    graph = "Two clusters"
    for stem, cases, labels, metrics in [
        ("bridge", ["bridge_"+str(w) for w in [1,.5,.2,.1,.05,.01,.001,0]],
         ["1",".5",".2",".1",".05",".01",".001","0"],
         [("gap","Algebraic connectivity"), ("final_d","Final disagreement"),
          ("normalized","Normalized trajectory RMSE")]),
        ("removal", ["control"]+[f"random_cut_{k}" for k in [1,2,3,5,10,15,20,21]],
         ["0","1","2","3","5","10","15","20","21"],
         [("disconnected","Fraction disconnected"), ("final_d","Final disagreement"),
          ("normalized","Normalized trajectory RMSE")])]:
        fig, axes = plt.subplots(1,3,figsize=(11,3.6),layout="constrained")
        for ax,(key,title) in zip(axes,metrics):
            for j,(mode,color) in enumerate(zip(MODES,COLORS)):
                if key in ("gap","disconnected") and j:
                    continue
                y = [stats[graph,c,mode][key][0] for c in cases]
                ax.plot(np.asarray(labels, dtype=float),y, ["o-","s--","^:"][j],
                        color=color,label=mode,ms=4)
            if stem == "bridge":
                ax.set_xscale("symlog", linthresh=.001)
                ax.set_xlim(1.3, -.00015)
                ax.set_xticks([1,.1,.01,.001,0], ["1","0.1","0.01","0.001","0"])
            else:
                ax.set_xticks([0,3,5,10,15,21])
            ax.set(title=title, xlabel="Bridge weight" if stem=="bridge" else "Edges removed")
            ax.grid(alpha=.2)
        axes[-1].legend(fontsize=8)
        save(fig,stem)

    fig, axes = plt.subplots(1,2,figsize=(8.4,3.7),layout="constrained")
    for j,mode in enumerate(MODES[1:],1):
        changes = np.array([.0001,.001,.01,.5,1])
        data = [stats[graph,"bridge_"+w,mode] for w in [".9999",".999",".99",".5","0"]
                for w in [("0"+w if w.startswith(".") else w)]]
        for key,ls in [("trajectory","-"),("prediction","--")]:
            axes[0].loglog(changes,[d[key][0] for d in data],ls,color=COLORS[j],
                           marker="o" if j==1 else "x",label=f"{mode} {key}")
        axes[1].loglog(changes,[d["error"][0] for d in data], "o-" if j==1 else "x--",
                       color=COLORS[j],label=mode)
    for ax,title in zip(axes,["Trajectory RMSE","First-order residual RMSE"]):
        ax.set(xlabel="Bridge weight reduction",title=title)
        ax.grid(alpha=.2)
        ax.legend(fontsize=7)
    save(fig,"prediction")


if __name__ == "__main__":
    main()
